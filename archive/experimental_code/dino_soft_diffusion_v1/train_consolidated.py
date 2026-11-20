#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E16: train one self-contained diffusion model directly on the GNN trunk feature."""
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

from .consolidated_model import ConsolidatedPhysicsDiffusion, STATE_DIM
from .contact_model import contact_features_from_prediction, oracle_floor_contact_features
from .coupled_generation import decode_contact_state
from .patch_wrench_generation import state_to_covariance
from .train_contact_latent_diffusion import decode_pose
from .train_coupled_generation import (
    add_dissipation_targets, deformation_metrics, dissipative_physics_losses,
    normalize_contact,
)
from .train_joint import prepare_joint
from .train_patch_wrench_generation import (
    covariance_area_proxy, dynamic_wrench_supervision, mechanics_losses,
    normalize_state, patch_area_loss, patch_loss, patch_wrench_targets,
    predicted_point_geometry, pressure_distribution_loss,
)
from .train_path import normalized_dino


DEG = 180 / math.pi
TRUNK_CHECKPOINT = "runs/plan_v3/seed_armA.pt"


def statistics(value: torch.Tensor, minimum: float) -> tuple[torch.Tensor, torch.Tensor]:
    return value.mean((0, 1), keepdim=True), value.std((0, 1), keepdim=True).clamp_min(minimum)


def trajectory_state(train: dict) -> dict:
    token_mean, token_scale = statistics(train["token"], 1e-3)
    condition_mean = train["condition"].mean(0, keepdim=True)
    condition_scale = train["condition"].std(0, keepdim=True).clamp_min(1e-4)
    return {
        "token_mean": token_mean, "token_scale": token_scale,
        "condition_mean": condition_mean, "condition_scale": condition_scale,
    }


def trunk_condition(batch: dict, state: dict) -> torch.Tensor:
    return (batch["condition"] - state["condition_mean"].to(batch["condition"].device)) / state[
        "condition_scale"
    ].to(batch["condition"].device)


def deformation_scale(train: dict) -> torch.Tensor:
    mask = train["is_soft"][:, None, None] & train["target_point_valid"]
    return torch.sqrt(
        (train["deformation"].square() * mask[..., None]).sum()
        / (mask.sum().clamp_min(1) * 3)
    ).clamp_min(.005).reshape(1, 1, 1, 1)


def balanced_indices(data: dict, size: int, generator: torch.Generator) -> torch.Tensor:
    soft = data["is_soft"].nonzero().flatten()
    rigid = (~data["is_soft"]).nonzero().flatten()
    half = size // 2
    result = torch.cat((
        soft[torch.randint(len(soft), (half,), generator=generator)],
        rigid[torch.randint(len(rigid), (size - half,), generator=generator)],
    ))
    return result[torch.randperm(size, generator=generator)]


def codec_forward(model, batch, state, scale):
    path = (batch["token"] - state["token_mean"].to(batch["token"].device)) / state[
        "token_scale"
    ].to(batch["token"].device)
    target = batch["deformation"] / scale
    feature, profile, normal, _, _ = oracle_floor_contact_features(batch)
    prediction, latent, compression = model.deformation(
        target, path, batch["point_reference"], batch["point_dino"],
        batch["point_valid"], feature, profile, normal,
    )
    return prediction, latent, compression, target


def codec_loss(prediction, latent, target, batch):
    mask = batch["target_point_valid"] & batch["point_valid"][:, None]
    weight = mask[..., None].to(prediction.dtype)
    reconstruction = ((prediction - target).square() * weight).sum() / (
        weight.sum().clamp_min(1) * 3
    )
    soft = batch["is_soft"]
    direction = 1 - F.cosine_similarity(
        (prediction[soft] * weight[soft]).flatten(1),
        (target[soft] * weight[soft]).flatten(1), dim=-1, eps=1e-4,
    ).mean()
    rigid = ~soft
    leakage = (
        prediction[rigid].square() * weight[rigid]
    ).sum() / (weight[rigid].sum().clamp_min(1) * 3)
    return reconstruction + .1 * direction + 2 * leakage + 1e-4 * latent.square().mean()


@torch.no_grad()
def codec_validation(model, data, state, scale, batch_size, device):
    model.eval(); sums = {"soft_rmse": 0., "soft_direction": 0., "rigid_leakage": 0.}
    counts = {"soft": 0, "rigid": 0}
    for start in range(0, len(data["token"]), batch_size):
        batch = {k: v[start:start + batch_size].to(device) for k, v in data.items()}
        prediction, _, _, _ = codec_forward(model, batch, state, scale)
        physical = prediction * scale
        rmse, direction, amplitude = deformation_metrics(physical, batch)
        soft = batch["is_soft"]; rigid = ~soft
        sums["soft_rmse"] += float(rmse[soft].sum())
        sums["soft_direction"] += float(direction[soft].sum())
        sums["rigid_leakage"] += float(amplitude[rigid].sum())
        counts["soft"] += int(soft.sum()); counts["rigid"] += int(rigid.sum())
    model.train()
    return {
        "soft_rmse": sums["soft_rmse"] / max(counts["soft"], 1),
        "soft_direction": sums["soft_direction"] / max(counts["soft"], 1),
        "rigid_leakage": sums["rigid_leakage"] / max(counts["rigid"], 1),
    }


@torch.no_grad()
def encode_targets(model, data, state, scale, batch_size, device):
    latents, contacts = [], []
    for start in range(0, len(data["token"]), batch_size):
        batch = {k: v[start:start + batch_size].to(device) for k, v in data.items()}
        _, latent, _, _ = codec_forward(model, batch, state, scale)
        _, _, normal, weight, _ = oracle_floor_contact_features(batch)
        active = (batch["physics_contact"] & batch["valid"]).float()
        anchor = torch.einsum("btn,bni->bti", weight, batch["point_reference"].float())
        contacts.append(torch.cat((active[..., None], anchor, normal[:, :, 0]), -1).cpu())
        latents.append(latent.cpu())
    return torch.cat(latents), torch.cat(contacts)


def decode_deformation(model, latent, path, contact, batch, scale):
    _, weight, active, anchor, normal_sequence = contact
    points = batch["point_reference"].shape[1]
    delta = batch["point_reference"][:, None].float() - anchor[:, :, None]
    distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    normal = normal_sequence[:, :, None].expand(-1, -1, points, -1)
    profile = torch.exp(-.5 * (distance / .45).square()) * active[..., None, None]
    feature = torch.cat((
        weight[..., None] * points, delta, distance, normal,
        active[..., None, None].expand(-1, path.shape[1], points, -1),
    ), -1)
    prediction, _ = model.deformation.decode(
        latent, path, batch["point_reference"], batch["point_dino"],
        batch["point_valid"], feature, profile, normal,
    )
    return prediction * scale


def decode_and_feedback(model, normalized, batch, state, norms):
    path, contact, latent, patch = model.split_state(normalized)
    contact_decoded = decode_contact_state(
        contact, norms["contact_mean"], norms["contact_scale"],
        batch["point_reference"], batch["point_valid"],
    )
    patch_state = patch * norms["patch_scale"] + norms["patch_mean"]
    contact_state = contact * norms["contact_scale"] + norms["contact_mean"]
    world_relative, signed_gap, velocity = predicted_point_geometry(path, batch, state)
    patch_decoded = model.pressure(
        contact_state, patch_state, batch["point_reference"], batch["point_dino"],
        batch["point_valid"], world_relative, signed_gap, velocity,
    )
    path, patch = model.mechanics_feedback(path, contact, patch, patch_decoded)
    # Recompute pressure after mechanics feedback, matching E15's same-step loop.
    patch_state = patch * norms["patch_scale"] + norms["patch_mean"]
    world_relative, signed_gap, velocity = predicted_point_geometry(path, batch, state)
    patch_decoded = model.pressure(
        contact_state, patch_state, batch["point_reference"], batch["point_dino"],
        batch["point_valid"], world_relative, signed_gap, velocity,
    )
    contact_decoded = (
        contact_decoded[0], patch_decoded[4], *contact_decoded[2:]
    )
    return model.join_state(path, contact, latent, patch), contact_decoded, patch_decoded


def clean_state(batch, state, latent, contact, patch, norms):
    path = (batch["token"] - state["token_mean"].to(batch["token"].device)) / state[
        "token_scale"
    ].to(batch["token"].device)
    return torch.cat((
        path,
        (contact - norms["contact_mean"].cpu()) / norms["contact_scale"].cpu(),
        (latent - norms["latent_mean"].cpu()) / norms["latent_scale"].cpu(),
        (patch - norms["patch_mean"].cpu()) / norms["patch_scale"].cpu(),
    ), -1)


def generated_losses(model, predicted, target, batch, state, norms, scale,
                     contact_decoded, patch_decoded, contact_weight=0.,
                     area_weight=.15, rigid_weight=5., path_weight=1.):
    path, contact, latent, patch = model.split_state(predicted)
    target_path, target_contact, target_latent, target_patch = model.split_state(target)
    base = (
        path_weight * F.mse_loss(path, target_path) + F.mse_loss(contact, target_contact)
        + F.mse_loss(latent, target_latent)
    )
    moment, impulse = patch_loss(patch, target_patch, batch["patch_active"].float())
    area = patch_area_loss(
        patch_decoded[1], target_patch * norms["patch_scale"] + norms["patch_mean"],
        batch["patch_active"],
    )
    pressure = pressure_distribution_loss(patch_decoded, batch, True)
    mechanics = mechanics_losses(path, contact_decoded, patch_decoded, batch, state)
    dynamic = dynamic_wrench_supervision(patch_decoded, path, batch, state)
    deformation = decode_deformation(
        model, latent * norms["latent_scale"] + norms["latent_mean"],
        path, contact_decoded, batch, scale,
    )
    rmse, direction, amplitude = deformation_metrics(deformation, batch)
    soft = batch["is_soft"]; rigid = ~soft
    reconstruction = rmse.square().mean()
    if soft.any(): reconstruction = reconstruction + .05 * (1 - direction[soft]).mean()
    if rigid.any(): reconstruction = reconstruction + rigid_weight * amplitude[rigid].square().mean()
    physical_contact = contact * norms["contact_scale"] + norms["contact_mean"]
    active_probability = torch.sigmoid(4 * (physical_contact[..., 0] - .5))
    active_target = (batch["physics_contact"] & batch["valid"]).to(active_probability.dtype)
    active_bce = F.binary_cross_entropy(
        active_probability[batch["valid"]], active_target[batch["valid"]],
    )
    physics = dissipative_physics_losses(path, deformation, batch, state)
    total = (
        base + .5 * reconstruction + contact_weight * active_bce
        + .5 * moment + .5 * impulse + area_weight * area
        + .02 * pressure + .05 * dynamic["target_torque"]
        + .05 * dynamic["target_centroid"] + .5 * mechanics["linear"]
        + .05 * mechanics["angular"] + .1 * (
            mechanics["zero_impulse"] + mechanics["air_persistence"]
        ) + .5 * physics["apex"] + .5 * physics["relaxation"] + .25 * physics["support"]
    )
    return total, deformation


def generated_state_rollin(model, target, batch, state, norms, abar, generator,
                           differentiable_steps=3):
    """Run a long no-gradient reverse prefix, then optimize the final steps."""
    start = len(abar) - 1
    current = torch.sqrt(abar[start]) * target + torch.sqrt(1 - abar[start]) * torch.randn(
        target.shape, device=target.device, generator=generator,
    )
    condition = trunk_condition(batch, state)

    def predict(value, index):
        step = torch.full((len(value),), index, device=value.device, dtype=torch.long)
        clean = model.denoise(
            value, step, condition, batch["dino_global"], batch["plane_features"],
            batch["physics_boundary_mask"],
        ).clamp(-6, 6)
        return decode_and_feedback(model, clean, batch, state, norms)

    def advance(value, clean, index):
        if index == 0:
            return clean
        epsilon = (value - torch.sqrt(abar[index]) * clean) / torch.sqrt(
            1 - abar[index],
        ).clamp_min(1e-6)
        return (
            torch.sqrt(abar[index - 1]) * clean
            + torch.sqrt(1 - abar[index - 1]) * epsilon
        )

    first_differentiable = differentiable_steps - 1
    for index in range(start, first_differentiable, -1):
        with torch.no_grad():
            clean, _, _ = predict(current, index)
            current = advance(current, clean, index)
        current = current.detach()
    result = decoded_contact = decoded_patch = None
    for index in range(first_differentiable, -1, -1):
        result, decoded_contact, decoded_patch = predict(current, index)
        current = advance(current, result, index)
    return result, decoded_contact, decoded_patch


@torch.no_grad()
def denoising_validation(model, data, target_state, state, norms, abar,
                         batch_size, device, seed=2718):
    """Deterministic high-noise validation used for checkpoint selection."""
    model.eval(); generator = torch.Generator(device=device).manual_seed(seed)
    sums = {"state_x0": 0., "path_x0": 0., "contact_x0": 0.,
            "latent_x0": 0., "patch_x0": 0.}; count = 0
    for start in range(0, len(data["token"]), batch_size):
        batch = {k: v[start:start + batch_size].to(device) for k, v in data.items()}
        target = target_state[start:start + len(batch["token"])].to(device)
        step = torch.full((len(target),), len(abar) - 1, device=device, dtype=torch.long)
        a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * target + torch.sqrt(1 - a) * torch.randn(
            target.shape, device=device, generator=generator,
        )
        predicted = model.denoise(
            noisy, step, trunk_condition(batch, state), batch["dino_global"],
            batch["plane_features"], batch["physics_boundary_mask"],
        ).clamp(-6, 6)
        predicted, _, _ = decode_and_feedback(model, predicted, batch, state, norms)
        pieces = model.split_state(predicted); truth = model.split_state(target)
        errors = [(left - right).square().mean((1, 2)) for left, right in zip(pieces, truth)]
        total = torch.stack(errors).mean(0)
        sums["state_x0"] += float(total.sum())
        for name, value in zip(("path_x0", "contact_x0", "latent_x0", "patch_x0"), errors):
            sums[name] += float(value.sum())
        count += len(target)
    model.train(); return {key: value / max(count, 1) for key, value in sums.items()}


@torch.no_grad()
def full_reverse_audit(model, data, targets, state, norms, scale, abar,
                       batch_size, device, seed=1618):
    model.eval(); generator = torch.Generator(device=device).manual_seed(seed)
    sums = {k: 0. for k in (
        "patch_area_ratio", "pressure_error_r", "com_rmse", "rotation_deg",
        "soft_direction", "rigid_leakage",
    )}; counts = {"all": 0, "active": 0, "soft": 0, "rigid": 0}
    tp = fp = fn = 0.
    for start in range(0, len(data["token"]), batch_size):
        batch = {k: v[start:start + batch_size].to(device) for k, v in data.items()}
        size = len(batch["token"]); current = torch.randn(
            size, batch["token"].shape[1], STATE_DIM, device=device, generator=generator,
        )
        cond = trunk_condition(batch, state)
        for index in range(len(abar) - 1, -1, -1):
            step = torch.full((size,), index, device=device, dtype=torch.long)
            clean = model.denoise(
                current, step, cond, batch["dino_global"], batch["plane_features"],
                batch["physics_boundary_mask"],
            ).clamp(-6, 6)
            clean, contact_decoded, patch_decoded = decode_and_feedback(
                model, clean, batch, state, norms,
            )
            a = abar[index]
            epsilon = (current - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
            current = clean if not index else (
                torch.sqrt(abar[index - 1]) * clean
                + torch.sqrt(1 - abar[index - 1]) * epsilon
            )
        path, _, latent, _ = model.split_state(current)
        deformation = decode_deformation(
            model, latent * norms["latent_scale"] + norms["latent_mean"], path,
            contact_decoded, batch, scale,
        )
        com, rotation = decode_pose(
            path, batch, state, torch.ones(size, device=device, dtype=torch.bool),
        )
        valid = batch["valid"]
        normalized_com_error = (
            (com - batch["com"]) / batch["radius"][:, None, None]
        ).square().sum(-1)
        episode_com_rmse = torch.sqrt(
            (normalized_com_error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        )
        sums["com_rmse"] += float(episode_com_rmse.sum())
        sums["rotation_deg"] += float((
            (rotation_geodesic(rotation, batch["rotation"]) * valid).sum(-1)
            / valid.sum(-1).clamp_min(1) * DEG
        ).sum())
        predicted_active = contact_decoded[2] >= .5
        target_active = batch["physics_contact"] & valid
        tp += float((predicted_active & target_active).sum())
        fp += float((predicted_active & ~target_active & valid).sum())
        fn += float((~predicted_active & target_active).sum())
        target_patch = targets["patch"][start:start + size].to(device)
        target_covariance = state_to_covariance(target_patch[..., :6])
        active = batch["patch_active"]
        if active.any():
            ratio = covariance_area_proxy(patch_decoded[1])[active] / covariance_area_proxy(
                target_covariance,
            )[active].clamp_min(1e-4)
            sums["patch_area_ratio"] += float(ratio.clamp_max(10).sum())
            sums["pressure_error_r"] += float(torch.linalg.vector_norm(
                patch_decoded[2] - batch["dynamic_pressure_centroid"], dim=-1,
            )[active].sum())
            counts["active"] += int(active.sum())
        _, direction, amplitude = deformation_metrics(deformation, batch)
        soft = batch["is_soft"]; rigid = ~soft
        sums["soft_direction"] += float(direction[soft].sum())
        sums["rigid_leakage"] += float(amplitude[rigid].sum())
        counts["soft"] += int(soft.sum()); counts["rigid"] += int(rigid.sum())
        counts["all"] += size
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    result = {
        k: v / max(
            counts["active"] if k in ("patch_area_ratio", "pressure_error_r")
            else counts["soft"] if k == "soft_direction"
            else counts["rigid"] if k == "rigid_leakage" else counts["all"], 1,
        ) for k, v in sums.items()
    }
    result.update(
        contact_precision=precision, contact_recall=recall,
        contact_f1=2 * precision * recall / max(precision + recall, 1e-8),
    )
    model.train(); return result


def save_checkpoint(path, model, args, state, norms, scale, curves, stage, audit=None):
    checkpoint = {
        "model": model.state_dict(), "args": vars(args), "trajectory_state": {
            k: v.cpu() for k, v in state.items()
        }, "normalization": {k: v.cpu() for k, v in norms.items()},
        "deformation_scale": scale.cpu(), "curves": curves, "stage": stage,
        "audit": audit, "architecture": "E16_direct_joint_single_checkpoint_v1",
        "upstream_learned_dependencies": [TRUNK_CHECKPOINT],
        "intermediate_checkpoint_dependencies": [],
        "oracle_inputs_at_inference": False, "posthoc_projection": False,
        "material_labels_are_inputs": False, "sealed_test_used": False,
    }
    torch.save(checkpoint, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E16_unified.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--codec-steps", type=int, default=3000)
    parser.add_argument("--diffusion-steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--codec-lr", type=float, default=2e-4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--audit-every", type=int, default=2000)
    parser.add_argument("--rollin-start", type=int, default=0)
    parser.add_argument("--rollin-batch", type=int, default=2)
    parser.add_argument("--rollin-check-every", type=int, default=25)
    parser.add_argument("--contact-weight", type=float, default=0.)
    parser.add_argument("--area-weight", type=float, default=.15)
    parser.add_argument("--rigid-weight", type=float, default=5.)
    parser.add_argument("--path-emphasis-start", type=int, default=0)
    parser.add_argument("--path-emphasis-weight", type=float, default=1.)
    parser.add_argument("--path-emphasis-lr", type=float, default=2e-5)
    parser.add_argument("--path-emphasis-seed", type=int, default=27182)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--skip-full-audit", action="store_true")
    parser.add_argument("--seed", type=int, default=1618)
    args = parser.parse_args(); seed_all(args.seed); device = torch.device(args.device)
    started = time.time(); payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    if payload.get("trunk") != TRUNK_CHECKPOINT:
        raise ValueError(f"cache trunk {payload.get('trunk')!r} is not {TRUNK_CHECKPOINT!r}")
    train_rows = payload["train"][:args.train_limit or None]
    validation_rows = payload["validation"][:args.validation_limit or None]
    train = add_dissipation_targets(prepare_joint(train_rows))
    validation = add_dissipation_targets(prepare_joint(validation_rows))
    dino_mean = train["dino_global"].mean(0, keepdim=True)
    dino_scale = train["dino_global"].std(0, keepdim=True).clamp_min(1e-5)
    train = normalized_dino(train, dino_mean, dino_scale)
    validation = normalized_dino(validation, dino_mean, dino_scale)
    state = trajectory_state(train); scale = deformation_scale(train).to(device)
    model = ConsolidatedPhysicsDiffusion(
        train["condition"].shape[-1], train["dino_global"].shape[-1],
        train["point_dino"].shape[-1], train["token"].shape[1],
    ).to(device).train()
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curves = {"codec": [], "diffusion": []}; indices = torch.Generator().manual_seed(args.seed)

    codec_parameters = list(model.deformation.parameters())
    optimizer = torch.optim.AdamW(codec_parameters, lr=args.codec_lr, weight_decay=1e-4)
    for step in range(1, args.codec_steps + 1):
        index = balanced_indices(train, args.batch, indices)
        batch = {k: v[index].to(device) for k, v in train.items()}
        prediction, latent, _, target = codec_forward(model, batch, state, scale)
        loss = codec_loss(prediction, latent, target, batch)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(codec_parameters, 1.); optimizer.step()
        if step % args.check_every == 0 or step == args.codec_steps:
            metrics = codec_validation(model, validation, state, scale, args.batch, device)
            metrics.update(step=step, elapsed_minutes=(time.time() - started) / 60)
            curves["codec"].append(metrics); print(json.dumps({"stage": "codec", **metrics}), flush=True)

    model.deformation.eval()
    train_latent, train_contact = encode_targets(model, train, state, scale, args.batch, device)
    validation_latent, validation_contact = encode_targets(
        model, validation, state, scale, args.batch, device,
    )
    train_patch = patch_wrench_targets(train); validation_patch = patch_wrench_targets(validation)
    _, latent_mean, latent_scale = normalize_state(train_latent)
    _, contact_mean, contact_scale = normalize_contact(train_contact)
    _, patch_mean, patch_scale = normalize_state(train_patch)
    norms = {
        "latent_mean": latent_mean.to(device), "latent_scale": latent_scale.to(device),
        "contact_mean": contact_mean.to(device), "contact_scale": contact_scale.to(device),
        "patch_mean": patch_mean.to(device), "patch_scale": patch_scale.to(device),
        "dino_mean": dino_mean.to(device), "dino_scale": dino_scale.to(device),
    }
    train_clean = clean_state(train, state, train_latent, train_contact, train_patch, norms)
    validation_targets = {"latent": validation_latent, "contact": validation_contact,
                          "patch": validation_patch}
    validation_clean = clean_state(
        validation, state, validation_latent, validation_contact, validation_patch, norms,
    )
    # Preserve the validated representation ceiling during generative training.
    for parameter in model.deformation.parameters(): parameter.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    _, abar = cosine_schedule(30, device)
    noise = torch.Generator(device=device).manual_seed(args.seed)
    best = float("inf")
    for step_index in range(1, args.diffusion_steps + 1):
        in_path_emphasis = bool(
            args.path_emphasis_start and step_index > args.path_emphasis_start
        )
        if args.path_emphasis_start and step_index == args.path_emphasis_start + 1:
            optimizer = torch.optim.AdamW(
                parameters, lr=args.path_emphasis_lr, weight_decay=1e-4,
            )
            noise = torch.Generator(device=device).manual_seed(args.path_emphasis_seed)
            indices = torch.Generator().manual_seed(args.path_emphasis_seed)
        in_rollin = bool(args.rollin_start and step_index > args.rollin_start)
        batch_size = args.rollin_batch if in_rollin else args.batch
        index = balanced_indices(train, batch_size, indices)
        batch = {k: v[index].to(device) for k, v in train.items()}
        target = train_clean[index].to(device)
        if in_rollin:
            predicted, contact_decoded, patch_decoded = generated_state_rollin(
                model, target, batch, state, norms, abar, noise,
            )
        else:
            step = torch.randint(30, (batch_size,), device=device, generator=noise)
            high = torch.rand(batch_size, device=device, generator=noise) < .6
            step = torch.where(
                high, torch.randint(20, 30, (batch_size,), device=device, generator=noise), step,
            )
            a = abar[step][:, None, None]
            noisy_state = torch.sqrt(a) * target + torch.sqrt(1 - a) * torch.randn(
                target.shape, device=device, generator=noise,
            )
            predicted = model.denoise(
                noisy_state, step, trunk_condition(batch, state), batch["dino_global"],
                batch["plane_features"], batch["physics_boundary_mask"],
            ).clamp(-6, 6)
            predicted, contact_decoded, patch_decoded = decode_and_feedback(
                model, predicted, batch, state, norms,
            )
        loss, _ = generated_losses(
            model, predicted, target, batch, state, norms, scale,
            contact_decoded, patch_decoded, args.contact_weight,
            args.area_weight, args.rigid_weight,
            args.path_emphasis_weight if in_path_emphasis else 1.,
        )
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.); optimizer.step()
        should_check = (
            (not in_rollin and step_index % args.check_every == 0)
            or (in_rollin and (step_index - args.rollin_start) % args.rollin_check_every == 0)
            or step_index == args.diffusion_steps
        )
        if should_check:
            metrics = denoising_validation(
                model, validation, validation_clean, state, norms, abar,
                args.batch, device,
            )
            phase = "path_emphasis" if in_path_emphasis else "rollin" if in_rollin else "one_step"
            record = {"step": step_index, "phase": phase,
                      "training_loss": float(loss.detach()),
                      **metrics, "elapsed_minutes": (time.time() - started) / 60}
            curves["diffusion"].append(record); print(json.dumps({"stage": "diffusion", **record}), flush=True)
            if record["state_x0"] < best:
                best = record["state_x0"]
                save_checkpoint(
                    output.with_name(f"{output.stem}_best.pt"), model, args, state,
                    norms, scale, curves, "diffusion",
                )
            if in_rollin:
                save_checkpoint(
                    output.with_name(f"{output.stem}_rollin.pt"), model, args, state,
                    norms, scale, curves, "rollin",
                )
        if args.audit_every and step_index % args.audit_every == 0:
            audit = full_reverse_audit(
                model, validation, validation_targets, state, norms, scale, abar,
                args.batch, device,
            )
            print(json.dumps({"stage": "full_reverse", "step": step_index, **audit}), flush=True)

    rollin_checkpoint = output.with_name(f"{output.stem}_rollin.pt")
    best_checkpoint = (
        rollin_checkpoint if rollin_checkpoint.exists()
        else output.with_name(f"{output.stem}_best.pt")
    )
    if best_checkpoint.exists():
        model.load_state_dict(torch.load(
            best_checkpoint, map_location=device, weights_only=False,
        )["model"])
    audit = None if args.skip_full_audit else full_reverse_audit(
        model, validation, validation_targets, state, norms, scale, abar, args.batch, device,
    )
    checkpoint = output.with_name(f"{output.stem}_final.pt")
    save_checkpoint(checkpoint, model, args, state, norms, scale, curves, "complete", audit)
    report = {
        "experiment": "E16_direct_joint_single_checkpoint", "checkpoint": str(checkpoint),
        "upstream_learned_dependencies": [TRUNK_CHECKPOINT],
        "intermediate_checkpoint_dependencies": [], "codec": curves["codec"],
        "diffusion": curves["diffusion"], "audit": audit,
        "train_episodes": len(train_rows), "validation_episodes": len(validation_rows),
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "oracle_inputs_at_inference": False, "posthoc_projection": False,
        "sealed_test_used": False, "elapsed_minutes": (time.time() - started) / 60,
    }
    output.write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
