#!/usr/bin/env python3
"""E11b: jointly diffuse path, contact patch, and graph deformation latent."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like

from .contact_model import (
    ContactDeformationAutoencoder, contact_features_from_prediction,
    oracle_floor_contact_features,
)
from .coupled_generation import CoupledPathContactLatentDenoiser, decode_contact_state
from .evaluate_joint import repeat
from .graph_model import ContactGraphRefiner, multiscale_knn
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_contact_latent_diffusion import decode_pose, oracle_contact
from .train_joint import prepare_joint
from .train_path import condition, normalized_dino, rebound


DEG = 180 / math.pi


def add_dissipation_targets(data, max_pairs=3, close_gap=2, minimum_flight=4):
    """Cache robust recorded contact events and terminal-rest supervision.

    Short non-contact holes inside a contact interval are closed before flight
    segmentation.  This avoids treating contact-label flicker as a bounce.
    Recorded future contact is used only to construct training targets.
    """
    episodes, frames = data["valid"].shape
    first = torch.zeros(episodes, max_pairs, frames, dtype=torch.bool)
    second = torch.zeros_like(first)
    pair_valid = torch.zeros(episodes, max_pairs, dtype=torch.bool)
    contact = data["physics_contact"].bool() & data["valid"].bool()
    for episode in range(episodes):
        active = contact[episode].clone()
        for start in range(frames):
            if active[start]:
                continue
            end = start
            while end < frames and not active[end]:
                end += 1
            if start and end < frames and end - start <= close_gap:
                active[start:end] = True
        flights, index = [], 0
        while index < frames:
            if active[index] or not data["valid"][episode, index]:
                index += 1; continue
            end = index
            while end < frames and not active[end] and data["valid"][episode, end]:
                end += 1
            if index > 0 and active[:index].any() and end - index >= minimum_flight:
                flights.append((index, end))
            index = end
        for pair, (left, right) in enumerate(zip(flights, flights[1:])):
            if pair >= max_pairs:
                break
            first[episode, pair, left[0]:left[1]] = True
            second[episode, pair, right[0]:right[1]] = True
            pair_valid[episode, pair] = True
    velocity = torch.linalg.vector_norm(data["com"][:, 1:] - data["com"][:, :-1], dim=-1)
    velocity = velocity / data["radius"][:, None].clamp_min(1e-6)
    angular = rotation_geodesic(data["rotation"][:, 1:], data["rotation"][:, :-1]) * DEG
    tail = min(5, frames - 1)
    kinematic_rest = (velocity[:, -tail:].amax(-1) < 0.05) & (angular[:, -tail:].amax(-1) < 10.)
    labelled_rest = (data["physics_rest"] & data["valid"]).any(-1)
    data["apex_first_mask"], data["apex_second_mask"] = first, second
    data["apex_pair_valid"] = pair_valid
    data["terminal_rest_target"] = kinematic_rest | labelled_rest
    return data


def dissipative_physics_losses(path, deformation, batch, state, apex_tolerance=0.02):
    """Differentiable losses on decoded clean trajectory; no pose projection."""
    dropped = torch.ones(len(path), device=path.device, dtype=torch.bool)
    com, rotation = decode_pose(path, batch, state, dropped)
    z = com[..., 2] / batch["radius"][:, None].clamp_min(1e-6)
    first_mask, second_mask = batch["apex_first_mask"], batch["apex_second_mask"]
    valid_pair = batch["apex_pair_valid"]
    first_peak = z[:, None].masked_fill(~first_mask, -1e4).amax(-1)
    second_peak = z[:, None].masked_fill(~second_mask, -1e4).amax(-1)
    apex = torch.relu(second_peak - first_peak - apex_tolerance).square()
    apex = (apex * valid_pair).sum() / valid_pair.sum().clamp_min(1)

    tail = min(6, com.shape[1] - 1)
    speed = torch.linalg.vector_norm(com[:, 1:] - com[:, :-1], dim=-1)
    speed = speed / batch["radius"][:, None].clamp_min(1e-6)
    angular = rotation_geodesic(rotation[:, 1:], rotation[:, :-1])
    deformation_speed = torch.linalg.vector_norm(
        deformation[:, 1:] - deformation[:, :-1], dim=-1,
    ).mean(-1)
    resting = batch["terminal_rest_target"].to(path.dtype)
    relaxation_episode = (
        speed[:, -tail:].square().mean(-1)
        + 0.25 * angular[:, -tail:].square().mean(-1)
        + deformation_speed[:, -tail:].square().mean(-1)
    )
    relaxation = (relaxation_episode * resting).sum() / resting.sum().clamp_min(1)

    canonical = (batch["point_reference"][:, None].float() + deformation)
    canonical = canonical * batch["radius"][:, None, None, None]
    world = com[:, :, None] + torch.einsum("btni,btij->btnj", canonical, rotation)
    floor = batch["physics_boundary_point"][:, 0, 2].float()
    terminal = world[:, -2:].mean(1)
    gap = (terminal[..., 2] - floor[:, None]) / batch["radius"][:, None].clamp_min(1e-6)
    point_valid = batch["point_valid"]
    minimum = gap.masked_fill(~point_valid, torch.inf).amin(-1, keepdim=True)
    relative = (gap - minimum).clamp_min(0)
    weights = torch.softmax((-relative / 0.03).masked_fill(~point_valid, -1e4), -1)
    xy = (terminal[..., :2] - com[:, -2:, None, :2].mean(1))
    xy = xy / batch["radius"][:, None, None].clamp_min(1e-6)
    centroid = (weights[..., None] * xy).sum(1)
    offset = torch.linalg.vector_norm(centroid, dim=-1)
    direction = centroid / offset[:, None].clamp_min(1e-4)
    along = ((xy - centroid[:, None]) * direction[:, None]).sum(-1)
    extent = torch.sqrt((weights * along.square()).sum(-1).clamp_min(1e-6))
    support_episode = torch.relu(offset + 0.02 - 2.0 * extent).square()
    penetration_episode = torch.relu(-minimum.squeeze(-1) - 0.01).square()
    support = ((support_episode + penetration_episode) * resting).sum() / resting.sum().clamp_min(1)
    return {"apex": apex, "relaxation": relaxation, "support": support}


@torch.no_grad()
def targets(autoencoder, data, deformation_scale, batch_size, device):
    latent, contact = [], []
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        feature, _, normal, weight, _ = oracle_floor_contact_features(batch)
        latent.append(autoencoder.encode(
            batch["deformation"] / deformation_scale, batch["point_reference"],
            batch["point_dino"], batch["point_valid"], feature,
        ).cpu())
        active = (batch["physics_contact"] & batch["valid"]).float()
        anchor = torch.einsum("btn,bni->bti", weight, batch["point_reference"].float())
        contact.append(torch.cat((active[..., None], anchor, normal[:, :, 0]), -1).cpu())
    return torch.cat(latent), torch.cat(contact)


def normalize_contact(train_contact, value=None):
    mean = train_contact.mean((0, 1), keepdim=True)
    scale = train_contact.std((0, 1), keepdim=True).clamp_min(0.05)
    return ((value if value is not None else train_contact) - mean) / scale, mean, scale


def deformation_metrics(deformation, batch):
    mask = batch["target_point_valid"] & batch["point_valid"][:, None]
    weight = mask[..., None].to(deformation.dtype)
    target = batch["deformation"]
    rmse = torch.sqrt(
        ((deformation - target).square() * weight).sum((1, 2, 3))
        / (weight.sum((1, 2, 3)).clamp_min(1) * 3)
    )
    dot = (deformation * target * weight).sum((1, 2, 3))
    norm = torch.sqrt(
        (deformation.square() * weight).sum((1, 2, 3))
        * (target.square() * weight).sum((1, 2, 3))
    ).clamp_min(1e-8)
    direction = dot / norm
    amplitude = torch.sqrt(
        (deformation.square() * weight).sum((1, 2, 3))
        / (weight.sum((1, 2, 3)).clamp_min(1) * 3)
    )
    return rmse, direction, amplitude


def decode_deformation(graph, latent, path, contact, batch, deformation_scale):
    sequence, weight, active, _, normal_sequence = contact
    frames, points = active.shape[1], batch["point_reference"].shape[1]
    anchor = sequence[..., 1:4]
    delta = batch["point_reference"][:, None].float() - anchor[:, :, None]
    distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    normal = normal_sequence[:, :, None].expand(-1, -1, points, -1)
    profile = torch.exp(-0.5 * (distance / 0.45).square()) * active[..., None, None]
    feature = torch.cat((
        weight[..., None] * points, delta, distance, normal,
        active[..., None, None].expand(-1, frames, points, -1),
    ), -1)
    return graph.decode(
        latent, path, batch["point_reference"], batch["point_dino"], batch["point_valid"],
        feature, profile, normal, batch["graph_short"], batch["graph_long"],
    ) * deformation_scale


@torch.no_grad()
def denoising_validation(model, graph, data, clean_latent, clean_contact, state, abar,
                         latent_mean, latent_scale, contact_mean, contact_scale,
                         deformation_scale, batch_size, device):
    model.eval(); total = {"soft_direction": 0., "soft_rmse": 0., "soft_amplitude": 0., "soft_target_amplitude": 0., "rigid_leakage": 0., "path_x0": 0., "apex_loss": 0., "relaxation_loss": 0., "support_loss": 0.}
    counts = {"soft": 0, "rigid": 0, "all": 0}
    generator = torch.Generator(device=device).manual_seed(112358)
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        size = len(batch["token"]); step = torch.full((size,), 29, device=device, dtype=torch.long)
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        target_latent = (clean_latent[start:start + size].to(device) - latent_mean) / latent_scale
        target_contact = clean_contact[start:start + size].to(device)
        a = abar[step][:, None, None]
        noise = lambda value: torch.sqrt(a) * value + torch.sqrt(1 - a) * torch.randn(
            value.shape, device=device, generator=generator,
        )
        plan = null_plan_like(batch["support_condition"]); cond = condition(batch, state, device, plan)
        path, contact, latent = model(
            noise(clean_path), noise(target_contact), noise(target_latent), step, cond,
            batch["plane_features"], batch["physics_boundary_mask"], batch["dino_global"],
        )
        decoded_contact = decode_contact_state(
            contact, contact_mean, contact_scale, batch["point_reference"], batch["point_valid"],
        )
        deformation = decode_deformation(
            graph, latent * latent_scale + latent_mean, path, decoded_contact,
            batch, deformation_scale,
        )
        physics = dissipative_physics_losses(path, deformation, batch, state)
        total["apex_loss"] += float(physics["apex"]) * size
        total["relaxation_loss"] += float(physics["relaxation"]) * size
        total["support_loss"] += float(physics["support"]) * size
        rmse, direction, amplitude = deformation_metrics(deformation, batch)
        soft = batch["is_soft"]; rigid = ~soft
        if soft.any():
            total["soft_direction"] += float(direction[soft].sum()); total["soft_rmse"] += float(rmse[soft].sum())
            total["soft_amplitude"] += float(amplitude[soft].sum())
            _, _, target_amplitude = deformation_metrics(batch["deformation"], batch)
            total["soft_target_amplitude"] += float(target_amplitude[soft].sum())
        if rigid.any(): total["rigid_leakage"] += float(amplitude[rigid].sum())
        total["path_x0"] += float((path - clean_path).square().mean((1, 2)).sum())
        counts["soft"] += int(soft.sum()); counts["rigid"] += int(rigid.sum()); counts["all"] += size
    model.train()
    return {
        "soft_direction": total["soft_direction"] / counts["soft"],
        "soft_rmse": total["soft_rmse"] / counts["soft"],
        "soft_amplitude": total["soft_amplitude"] / counts["soft"],
        "soft_target_amplitude": total["soft_target_amplitude"] / counts["soft"],
        "rigid_leakage": total["rigid_leakage"] / counts["rigid"],
        "path_x0": total["path_x0"] / counts["all"],
        "apex_loss": total["apex_loss"] / counts["all"],
        "relaxation_loss": total["relaxation_loss"] / counts["all"],
        "support_loss": total["support_loss"] / counts["all"],
    }


@torch.no_grad()
def full_audit(model, graph, data, state, abar, latent_mean, latent_scale,
               contact_mean, contact_scale, deformation_scale, samples, batch_size, device):
    model.eval(); sums = {key: 0. for key in (
        "soft_first_direction", "soft_best_direction", "soft_first_rmse", "soft_best_rmse",
        "soft_first_amplitude", "rigid_false_deformation", "soft_rebound", "rigid_rebound",
        "contact_precision", "contact_recall", "contact_anchor_error", "soft_com_rmse",
        "rigid_com_rmse", "soft_rotation", "rigid_rotation",
    )}; counts = {"soft": 0, "rigid": 0, "contact": 0}
    contact_counts = {"tp": 0., "fp": 0., "fn": 0.}
    physics_sums = {"apex_loss": 0., "relaxation_loss": 0., "support_loss": 0.}
    physics_count = 0
    generator = torch.Generator(device=device).manual_seed(223606)
    for start in range(0, len(data["token"]), batch_size):
        source = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        size = len(source["token"]); batch = {key: repeat(value, samples) for key, value in source.items()}
        plan = null_plan_like(batch["support_condition"]); cond = condition(batch, state, device, plan)
        path = torch.randn((size * samples, batch["token"].shape[1], 6), device=device, generator=generator)
        contact = torch.randn((size * samples, batch["token"].shape[1], 7), device=device, generator=generator)
        latent = torch.randn((size * samples, batch["token"].shape[1], latent_mean.shape[-1]), device=device, generator=generator)
        for index in range(len(abar) - 1, -1, -1):
            step = torch.full((size * samples,), index, device=device, dtype=torch.long)
            clean_path, clean_contact, clean_latent = model(
                path, contact, latent, step, cond, batch["plane_features"],
                batch["physics_boundary_mask"], batch["dino_global"],
            )
            a = abar[index]
            def update(value, clean):
                epsilon = (value - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
                return torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon if index else clean
            path, contact, latent = update(path, clean_path.clamp(-6, 6)), update(contact, clean_contact.clamp(-6, 6)), update(latent, clean_latent.clamp(-6, 6))
        decoded_contact = decode_contact_state(
            contact, contact_mean, contact_scale, batch["point_reference"], batch["point_valid"],
        )
        deformation = decode_deformation(
            graph, latent * latent_scale + latent_mean, path, decoded_contact, batch, deformation_scale,
        )
        physics = dissipative_physics_losses(path, deformation, batch, state)
        for key, value in physics.items():
            physics_sums[f"{key}_loss"] += float(value) * size * samples
        physics_count += size * samples
        rmse, direction, amplitude = deformation_metrics(deformation, batch)
        rmse, direction, amplitude = (value.reshape(size, samples) for value in (rmse, direction, amplitude))
        com, rotation = decode_pose(path, batch, state, torch.ones(size * samples, device=device, dtype=torch.bool))
        com = com.reshape(size, samples, *com.shape[1:]); rotation = rotation.reshape(size, samples, *rotation.shape[1:])
        com_error = torch.sqrt((((com - source["com"][:, None]) / source["radius"][:, None, None, None]).square().sum(-1) * source["valid"][:, None]).sum(-1) / source["valid"].sum(-1, keepdim=True).clamp_min(1))
        rotation_error = (rotation_geodesic(rotation, source["rotation"][:, None]) * source["valid"][:, None]).sum(-1) / source["valid"].sum(-1, keepdim=True).clamp_min(1)
        generated_contact = decoded_contact[2].reshape(size, samples, -1) >= 0.5
        flat_com = com.reshape(size * samples, *com.shape[2:])
        generated_rebound = rebound(flat_com, generated_contact.reshape(size * samples, -1), batch["valid"], batch["radius"]).reshape(size, samples)
        target_active = source["physics_contact"] & source["valid"]
        predicted_active = generated_contact[:, 0]
        contact_counts["tp"] += float((predicted_active & target_active).sum())
        contact_counts["fp"] += float((predicted_active & ~target_active & source["valid"]).sum())
        contact_counts["fn"] += float((~predicted_active & target_active).sum())
        _, target_weight, _, _, _ = oracle_contact(source)
        target_anchor = torch.einsum("btn,bni->bti", target_weight, source["point_reference"].float())
        predicted_anchor = decoded_contact[3].reshape(size, samples, -1, 3)[:, 0]
        if target_active.any():
            sums["contact_anchor_error"] += float(torch.linalg.vector_norm(predicted_anchor - target_anchor, dim=-1)[target_active].sum())
            counts["contact"] += int(target_active.sum())
        for name, selector in (("soft", source["is_soft"]), ("rigid", ~source["is_soft"])):
            number = int(selector.sum()); counts[name] += number
            if not number: continue
            sums[f"{name}_com_rmse"] += float(com_error[selector, 0].sum())
            sums[f"{name}_rotation"] += float(rotation_error[selector, 0].sum())
            sums[f"{name}_rebound"] += float(generated_rebound[selector, 0].sum())
        soft = source["is_soft"]; rigid = ~soft
        if soft.any():
            sums["soft_first_direction"] += float(direction[soft, 0].sum()); sums["soft_best_direction"] += float(direction[soft].amax(-1).sum())
            sums["soft_first_rmse"] += float(rmse[soft, 0].sum()); sums["soft_best_rmse"] += float(rmse[soft].amin(-1).sum()); sums["soft_first_amplitude"] += float(amplitude[soft, 0].sum())
        if rigid.any(): sums["rigid_false_deformation"] += float(amplitude[rigid, 0].sum())
        print(json.dumps({"audit": min(start + size, len(data["token"])), "total": len(data["token"])}), flush=True)
    precision = contact_counts["tp"] / max(contact_counts["tp"] + contact_counts["fp"], 1)
    recall = contact_counts["tp"] / max(contact_counts["tp"] + contact_counts["fn"], 1)
    result = {}
    for key, value in sums.items():
        denominator = counts["contact"] if key == "contact_anchor_error" else counts["rigid"] if key.startswith("rigid") else counts["soft"]
        result[key] = value / max(denominator, 1)
    result.update(contact_precision=precision, contact_recall=recall, contact_f1=2 * precision * recall / max(precision + recall, 1e-8))
    result.update({f"generated_{key}": value / max(physics_count, 1) for key, value in physics_sums.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--graph", default="runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt")
    parser.add_argument("--latent-state", default="runs/dino_soft_diffusion_v1/E10e_self_contact_graph_diffusion_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E11b_coupled_generation.json")
    parser.add_argument("--device", default="mps"); parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=16); parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--train-limit", type=int, default=0); parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--check-every", type=int, default=250); parser.add_argument("--minimum-steps", type=int, default=1250)
    parser.add_argument("--patience", type=int, default=4); parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--high-noise-fraction", type=float, default=0.6); parser.add_argument("--seed", type=int, default=1102)
    parser.add_argument("--resume", default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--reconstruction-weight", type=float, default=0.5)
    parser.add_argument("--direction-weight", type=float, default=0.05)
    parser.add_argument("--amplitude-weight", type=float, default=0.0)
    parser.add_argument("--apex-weight", type=float, default=0.0)
    parser.add_argument("--relaxation-weight", type=float, default=0.0)
    parser.add_argument("--support-weight", type=float, default=0.0)
    parser.add_argument("--physics-heads-only", action="store_true")
    args = parser.parse_args(); seed_all(args.seed); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train_rows = payload["train"][:args.train_limit or None]
    validation_rows = payload["validation"][:args.validation_limit or None]
    train = add_dissipation_targets(prepare_joint(train_rows))
    validation = add_dissipation_targets(prepare_joint(validation_rows))
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    train = normalized_dino(train, path_state["dino_mean"], path_state["dino_scale"]); validation = normalized_dino(validation, path_state["dino_mean"], path_state["dino_scale"])
    for data in (train, validation):
        short, long = multiscale_knn(data["point_reference"], data["point_valid"]); data["graph_short"], data["graph_long"] = short, long
    state = torch.load(args.c1, map_location=device, weights_only=False)
    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    base_ae = ContactDeformationAutoencoder(ae_state["latent_dim"]); base_ae.load_state_dict(ae_state["model"])
    graph = ContactGraphRefiner(base_ae).to(device); graph.load_state_dict(torch.load(args.graph, map_location="cpu", weights_only=False)["model"]); graph.eval()
    for parameter in graph.parameters(): parameter.requires_grad_(False)
    deformation_scale = ae_state["deformation_scale"].to(device)
    train_latent, train_contact_raw = targets(graph.base, train, deformation_scale, args.batch, device)
    validation_latent, validation_contact_raw = targets(graph.base, validation, deformation_scale, args.batch, device)
    latent_state = torch.load(args.latent_state, map_location="cpu", weights_only=False)
    latent_mean, latent_scale = latent_state["latent_mean"].to(device), latent_state["latent_scale"].to(device)
    train_contact, contact_mean, contact_scale = normalize_contact(train_contact_raw)
    validation_contact = (validation_contact_raw - contact_mean) / contact_scale
    contact_mean, contact_scale = contact_mean.to(device), contact_scale.to(device)
    frames = train["token"].shape[1]; condition_dim = train["condition"].shape[-1] + 5
    prior = ProtectedDinoPathDenoiser(load_c1(state, condition_dim, frames, device), 6, condition_dim, train["dino_global"].shape[-1], frames).to(device)
    prior.load_state_dict(path_state["model"]); prior.eval()
    model = CoupledPathContactLatentDenoiser(prior, ae_state["latent_dim"], condition_dim, train["dino_global"].shape[-1], frames).to(device).train()
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=False)["model"])
    if args.physics_heads_only:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for head in (model.path_residual, model.contact):
            for parameter in head.parameters():
                parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4)
    _, abar = cosine_schedule(30, device); noise = torch.Generator(device=device).manual_seed(args.seed); indices = torch.Generator().manual_seed(args.seed)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); curve, best, stale = [], float("inf"), 0; started = time.time()
    if args.eval_only:
        audit = full_audit(model, graph, validation, state, abar, latent_mean, latent_scale,
                           contact_mean, contact_scale, deformation_scale,
                           args.samples, args.batch, device)
        report = {"experiment": "E13_dissipative_joint_generation_checkpoint_audit",
                  "checkpoint": args.resume, "full_reverse_samples": args.samples,
                  "audit": audit, "oracle_inputs_at_inference": False,
                  "posthoc_projection": False, "sealed_test_used": False}
        output.write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2)); return
    for step_index in range(1, args.steps + 1):
        index = torch.randint(len(train["token"]), (args.batch,), generator=indices)
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        clean_contact = train_contact[index].to(device); clean_latent = (train_latent[index].to(device) - latent_mean) / latent_scale
        step = torch.randint(30, (args.batch,), device=device, generator=noise); high = torch.rand(args.batch, device=device, generator=noise) < args.high_noise_fraction
        step = torch.where(high, torch.randint(20, 30, (args.batch,), device=device, generator=noise), step); a = abar[step][:, None, None]
        noisy = lambda value: torch.sqrt(a) * value + torch.sqrt(1 - a) * torch.randn(value.shape, device=device, generator=noise)
        plan = null_plan_like(batch["support_condition"]); cond = condition(batch, state, device, plan)
        predicted_path, predicted_contact, predicted_latent = model(noisy(clean_path), noisy(clean_contact), noisy(clean_latent), step, cond, batch["plane_features"], batch["physics_boundary_mask"], batch["dino_global"])
        path_loss = (predicted_path - clean_path).square().mean(); contact_loss = (predicted_contact - clean_contact).square().mean(); latent_loss = (predicted_latent - clean_latent).square().mean()
        decoded_contact = decode_contact_state(predicted_contact, contact_mean, contact_scale, batch["point_reference"], batch["point_valid"])
        deformation = decode_deformation(graph, predicted_latent * latent_scale + latent_mean, predicted_path, decoded_contact, batch, deformation_scale)
        rmse, direction, amplitude = deformation_metrics(deformation, batch); soft = batch["is_soft"]; rigid = ~soft
        reconstruction = rmse.square().mean(); direction_loss = (1 - direction[soft]).mean(); rigid_loss = amplitude[rigid].square().mean()
        _, _, target_amplitude = deformation_metrics(batch["deformation"], batch)
        amplitude_loss = F.smooth_l1_loss(
            torch.log(amplitude[soft].clamp_min(1e-4)),
            torch.log(target_amplitude[soft].clamp_min(1e-4)),
        )
        physics = dissipative_physics_losses(predicted_path, deformation, batch, state)
        loss = (path_loss + contact_loss + latent_loss
                + args.reconstruction_weight * reconstruction
                + args.direction_weight * direction_loss
                + args.amplitude_weight * amplitude_loss + 5 * rigid_loss
                + args.apex_weight * physics["apex"]
                + args.relaxation_weight * physics["relaxation"]
                + args.support_weight * physics["support"])
        optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step_index % args.check_every: continue
        metrics = denoising_validation(model, graph, validation, validation_latent, validation_contact, state, abar, latent_mean, latent_scale, contact_mean, contact_scale, deformation_scale, args.batch, device)
        amplitude_deficit = max(0., metrics["soft_target_amplitude"] - metrics["soft_amplitude"])
        objective = (metrics["soft_rmse"] + 0.1 * (1 - metrics["soft_direction"])
                     + 2 * metrics["rigid_leakage"] + 0.05 * metrics["path_x0"]
                     + args.amplitude_weight * amplitude_deficit
                     + args.apex_weight * metrics["apex_loss"]
                     + args.relaxation_weight * metrics["relaxation_loss"]
                     + args.support_weight * metrics["support_loss"])
        improved = objective < best - 1e-4; stale = 0 if improved else stale + 1; best = min(best, objective)
        metrics.update(
            step=step_index, objective=objective,
            train_apex=float(physics["apex"].detach()),
            train_relaxation=float(physics["relaxation"].detach()),
            train_support=float(physics["support"].detach()),
            elapsed_minutes=(time.time() - started) / 60,
        ); curve.append(metrics); print(json.dumps(metrics), flush=True)
        checkpoint = {"model": model.state_dict(), "curve": curve, "args": vars(args), "latent_mean": latent_mean.cpu(), "latent_scale": latent_scale.cpu(), "contact_mean": contact_mean.cpu(), "contact_scale": contact_scale.cpu(), "latent_dim": ae_state["latent_dim"], "architecture": ("joint_path_contact_graph_latent_diffusion_physics_heads_v1" if args.physics_heads_only else "joint_path_contact_graph_latent_diffusion_v1"), "oracle_inputs_at_inference": False, "sealed_test_used": False}
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        if step_index >= args.minimum_steps and stale >= args.patience: break
    best_state = torch.load(output.with_name(f"{output.stem}_best.pt"), map_location=device, weights_only=False); model.load_state_dict(best_state["model"])
    audit = full_audit(model, graph, validation, state, abar, latent_mean, latent_scale, contact_mean, contact_scale, deformation_scale, args.samples, args.batch, device)
    report = {"experiment": "E13_dissipative_joint_path_contact_deformation_diffusion", "curve": curve, "best_step": min(curve, key=lambda row: row["objective"])["step"], "full_reverse_samples": args.samples, "audit": audit, "oracle_inputs_at_inference": False, "posthoc_projection": False, "sealed_test_used": False}
    output.write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
