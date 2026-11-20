#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""Build deployable E11b coupled candidates for E11d ranking."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like

from .contact_model import ContactDeformationAutoencoder, ContactPatchPredictor
from .coupled_generation import CoupledPathContactLatentDenoiser, decode_contact_state
from .evaluate_joint import repeat
from .graph_model import ContactGraphRefiner, multiscale_knn
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_contact_latent_diffusion import decode_pose
from .train_coupled_generation import decode_deformation, deformation_metrics
from .train_joint import prepare_joint
from .train_path import condition, normalized_dino


@torch.no_grad()
def intrinsic_physics(path, deformation, batch, state):
    """Deployment-available dissipative and deformed-support diagnostics."""
    dropped = torch.ones(len(path), device=path.device, dtype=torch.bool)
    com, rotation = decode_pose(path, batch, state, dropped)
    canonical = (batch["point_reference"][:, None].float() + deformation)
    canonical = canonical * batch["radius"][:, None, None, None]
    world = com[:, :, None] + torch.einsum("btni,btij->btnj", canonical, rotation)
    floor = batch["physics_boundary_point"][:, 0, 2].float()
    point_gap = (world[..., 2] - floor[:, None, None])
    point_gap = point_gap / batch["radius"][:, None, None].clamp_min(1e-6)
    point_gap = point_gap.masked_fill(~batch["point_valid"][:, None], torch.inf)
    gap = point_gap.amin(-1)
    contact = gap <= 0.02

    previous_com = torch.cat((batch["observed_com"][:, None], com[:, :-1]), 1)
    speed = torch.linalg.vector_norm(com - previous_com, dim=-1)
    speed = speed / batch["radius"][:, None].clamp_min(1e-6)
    previous_rotation = torch.cat((batch["observed_rotation"][:, None], rotation[:, :-1]), 1)
    angle = rotation_geodesic(previous_rotation, rotation) * 180 / torch.pi
    deformation_speed = torch.linalg.vector_norm(
        deformation[:, 1:] - deformation[:, :-1], dim=-1,
    ).mean(-1)
    deformation_speed = torch.cat((deformation_speed[:, :1], deformation_speed), 1)
    tail = min(6, path.shape[1])
    settled = (
        (speed[:, -tail:].mean(-1) < 0.05)
        & (angle[:, -tail:].mean(-1) < 10.)
        & (deformation_speed[:, -tail:].mean(-1) < 0.01)
        & contact[:, -2:].all(-1)
    )
    relaxation = (
        speed[:, -tail:].mean(-1) + angle[:, -tail:].mean(-1) / 180
        + deformation_speed[:, -tail:].mean(-1)
    )

    terminal = world[:, -2:].mean(1)
    terminal_gap = (terminal[..., 2] - floor[:, None])
    terminal_gap = terminal_gap / batch["radius"][:, None].clamp_min(1e-6)
    terminal_gap = terminal_gap.masked_fill(~batch["point_valid"], torch.inf)
    minimum = terminal_gap.amin(-1, keepdim=True)
    relative = (terminal_gap - minimum).clamp_min(0)
    weights = torch.softmax(
        (-relative / 0.03).masked_fill(~batch["point_valid"], -1e4), -1,
    )
    center = com[:, -2:, :2].mean(1)
    xy = (terminal[..., :2] - center[:, None])
    xy = xy / batch["radius"][:, None, None].clamp_min(1e-6)
    centroid = (weights[..., None] * xy).sum(1)
    offset = torch.linalg.vector_norm(centroid, dim=-1)
    direction = centroid / offset[:, None].clamp_min(1e-4)
    along = ((xy - centroid[:, None]) * direction[:, None]).sum(-1)
    extent = torch.sqrt((weights * along.square()).sum(-1).clamp_min(1e-6))
    support_margin = 2 * extent - offset
    support_valid = (support_margin >= 0.02) & (minimum.squeeze(-1).abs() <= 0.05)

    apex_valid, apex_excess = [], []
    for trajectory, active, valid, radius in zip(
        com.detach().cpu(), contact.detach().cpu(), batch["valid"].detach().cpu(),
        batch["radius"].detach().cpu(),
    ):
        active = active & valid
        for start in range(len(active)):
            if active[start]:
                continue
            end = start
            while end < len(active) and not active[end]:
                end += 1
            if start and end < len(active) and end - start <= 2:
                active[start:end] = True
        flights, index = [], 0
        while index < len(active):
            if active[index] or not valid[index]:
                index += 1; continue
            end = index
            while end < len(active) and not active[end] and valid[end]:
                end += 1
            if index > 0 and active[:index].any() and end - index >= 4:
                flights.append(float(trajectory[index:end, 2].amax() / radius))
            index = end
        excess = max((right - left - 0.02 for left, right in zip(flights, flights[1:])), default=0.)
        apex_excess.append(max(excess, 0.)); apex_valid.append(excess <= 0.)
    apex_valid = torch.tensor(apex_valid, device=path.device)
    apex_excess = torch.tensor(apex_excess, device=path.device, dtype=path.dtype)
    nonpenetrating = ~(gap < -0.01).any(-1)
    admissible = nonpenetrating & apex_valid & (~settled | support_valid)
    return {
        "apex_valid": apex_valid, "apex_excess": apex_excess,
        "nonpenetrating": nonpenetrating, "settled": settled,
        "deformed_support_valid": support_valid,
        "deformed_support_margin": support_margin,
        "terminal_relaxation": relaxation, "admissible": admissible,
    }


@torch.no_grad()
def build(args, rows, samples, split, device):
    data = prepare_joint(rows)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    data = normalized_dino(data, path_state["dino_mean"], path_state["dino_scale"])
    short, long = multiscale_knn(data["point_reference"], data["point_valid"])
    data["graph_short"], data["graph_long"] = short, long
    state = torch.load(args.c1, map_location=device, weights_only=False)
    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    base_ae = ContactDeformationAutoencoder(ae_state["latent_dim"]); base_ae.load_state_dict(ae_state["model"])
    graph = ContactGraphRefiner(base_ae).to(device); graph.load_state_dict(torch.load(args.graph, map_location="cpu", weights_only=False)["model"]); graph.eval()
    predictor = ContactPatchPredictor().to(device); predictor.load_state_dict(torch.load(args.contact, map_location="cpu", weights_only=False)["model"]); predictor.eval()
    checkpoint = torch.load(args.joint, map_location="cpu", weights_only=False)
    frames = data["token"].shape[1]; condition_dim = data["condition"].shape[-1] + 5
    prior = ProtectedDinoPathDenoiser(load_c1(state, condition_dim, frames, device), 6, condition_dim, data["dino_global"].shape[-1], frames).to(device)
    prior.load_state_dict(path_state["model"]); prior.eval()
    model = CoupledPathContactLatentDenoiser(prior, checkpoint["latent_dim"], condition_dim, data["dino_global"].shape[-1], frames).to(device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    latent_mean, latent_scale = checkpoint["latent_mean"].to(device), checkpoint["latent_scale"].to(device)
    contact_mean, contact_scale = checkpoint["contact_mean"].to(device), checkpoint["contact_scale"].to(device)
    deformation_scale = ae_state["deformation_scale"].to(device)
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed + (0 if split == "train" else 10000))
    names = ("candidate", "global_visual", "local_visual", "direction", "rmse", "amplitude", "target_amplitude", "utility", "valid", "is_soft", "apex_valid", "apex_excess", "nonpenetrating", "settled", "deformed_support_valid", "deformed_support_margin", "terminal_relaxation", "admissible")
    collected = {key: [] for key in names}; started = time.time()
    for start in range(0, len(data["token"]), args.batch):
        source = {key: value[start:start + args.batch].to(device) for key, value in data.items()}
        size = len(source["token"]); batch = {key: repeat(value, samples) for key, value in source.items()}
        plan = null_plan_like(batch["support_condition"]); cond = condition(batch, state, device, plan)
        path = torch.randn((size * samples, frames, 6), device=device, generator=generator)
        contact = torch.randn((size * samples, frames, 7), device=device, generator=generator)
        latent = torch.randn((size * samples, frames, checkpoint["latent_dim"]), device=device, generator=generator)
        for index in range(len(abar) - 1, -1, -1):
            step = torch.full((size * samples,), index, device=device, dtype=torch.long)
            clean_path, clean_contact, clean_latent = model(path, contact, latent, step, cond, batch["plane_features"], batch["physics_boundary_mask"], batch["dino_global"])
            a = abar[index]
            def update(value, clean):
                clean = clean.clamp(-6, 6); epsilon = (value - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
                return torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon if index else clean
            path, contact, latent = update(path, clean_path), update(contact, clean_contact), update(latent, clean_latent)
        decoded_contact = decode_contact_state(contact, contact_mean, contact_scale, batch["point_reference"], batch["point_valid"])
        deformation = decode_deformation(graph, latent * latent_scale + latent_mean, path, decoded_contact, batch, deformation_scale)
        physics = intrinsic_physics(path, deformation, batch, state)
        rmse, direction, amplitude = deformation_metrics(deformation, batch)
        _, _, target_amplitude = deformation_metrics(batch["deformation"], batch)
        relative_amplitude = (amplitude - target_amplitude).abs() / target_amplitude.clamp_min(0.005)
        utility = torch.where(batch["is_soft"], direction - 4 * rmse - 0.1 * relative_amplitude, -50 * rmse - 5 * amplitude)
        sequence, weight, active, _, normal_sequence = decoded_contact
        visual_point = predictor.point_dino(batch["point_dino"].float())
        local_visual = torch.einsum("btn,bnd->btd", weight, visual_point)
        global_visual = predictor.global_dino(batch["dino_global"])
        point_mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        mask = point_mask[..., None].to(deformation.dtype)
        normal = normal_sequence[:, :, None].expand_as(deformation)
        compression = ((deformation * normal).sum(-1) * weight).sum(-1)
        tangent = deformation - (deformation * normal).sum(-1, keepdim=True) * normal
        tangential = torch.sqrt((tangent.square() * mask).sum((2, 3)) / (mask.sum((2, 3)).clamp_min(1) * 3))
        frame_amplitude = torch.sqrt((deformation.square() * mask).sum((2, 3)) / (mask.sum((2, 3)).clamp_min(1) * 3))
        maximum = torch.linalg.vector_norm(deformation, dim=-1).masked_fill(~point_mask, 0).amax(-1)
        candidate = torch.cat((path, sequence, latent, torch.stack((frame_amplitude, compression, tangential, maximum), -1)), -1)
        def grouped(value): return value.reshape(size, samples, *value.shape[1:]).cpu().half()
        collected["candidate"].append(grouped(candidate)); collected["global_visual"].append(grouped(global_visual)[:, 0]); collected["local_visual"].append(grouped(local_visual))
        for name, value in (("direction", direction), ("rmse", rmse), ("amplitude", amplitude), ("target_amplitude", target_amplitude), ("utility", utility)):
            collected[name].append(grouped(value).float())
        for name, value in physics.items():
            collected[name].append(grouped(value).float() if value.dtype.is_floating_point else grouped(value))
        collected["valid"].append(source["valid"].cpu()); collected["is_soft"].append(source["is_soft"].cpu())
        print(json.dumps({"split": split, "episodes": min(start + size, len(data["token"])), "total": len(data["token"]), "elapsed_minutes": (time.time() - started) / 60}), flush=True)
    result = {key: torch.cat(value) for key, value in collected.items()}
    result.update(samples=samples, split=split, seed=args.seed, candidate_inputs_use_future=False, quality_targets_use_future_for_training_or_audit=True, sealed_test_used=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--contact", default="runs/dino_soft_diffusion_v1/E8b_observed_mask_contact_predictor_best.pt")
    parser.add_argument("--graph", default="runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt")
    parser.add_argument("--joint", default="runs/dino_soft_diffusion_v1/E11b_coupled_generation_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E11d_candidates.pt")
    parser.add_argument("--device", default="mps"); parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--train-samples", type=int, default=8); parser.add_argument("--validation-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1104)
    args = parser.parse_args(); device = torch.device(args.device); payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    result = {"train": build(args, payload["train"], args.train_samples, "train", device), "validation": build(args, payload["validation"], args.validation_samples, "validation", device)}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); torch.save(result, output); print(f"wrote {output}")


if __name__ == "__main__": main()
