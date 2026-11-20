#!/usr/bin/env python3
"""Sample E2 end to end on UID-disjoint validation trajectories."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like
from experiments.realistic_box_support_diffusion_v1.core import decode_boundary_chart

from .joint_model import JointPathDeformationDiffusion, sample_joint
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_joint import prepare_joint, to_world_deformation
from .train_path import condition, normalized_dino, rebound


DEG = 180 / math.pi


def repeat(value, samples):
    return value[:, None].expand(-1, samples, *value.shape[1:]).reshape(
        value.shape[0] * samples, *value.shape[1:],
    )


def point_amplitude(value, mask):
    weight = mask[..., None].to(value.dtype)
    return torch.sqrt(
        (value.square() * weight).sum((1, 2, 3))
        / (weight.sum((1, 2, 3)).clamp_min(1) * 3)
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--checkpoint", default="runs/dino_soft_diffusion_v1/E2_joint_deformation_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E2_joint_sample_audit.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--shuffle-dino", action="store_true")
    args = parser.parse_args(); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    validation = prepare_joint(payload["validation"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("world_deformation", False):
        validation = to_world_deformation(validation)
    validation = normalized_dino(
        validation, checkpoint["dino_mean"], checkpoint["dino_scale"],
    )
    if args.shuffle_dino:
        generator_cpu = torch.Generator().manual_seed(20261015)
        order = torch.randperm(len(validation["dino_global"]), generator=generator_cpu)
        validation["dino_global"] = validation["dino_global"][order]
        validation["point_dino"] = validation["point_dino"][order]
    state = torch.load(args.c1, map_location=device, weights_only=False)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    frames = validation["token"].shape[1]
    condition_dim = validation["condition"].shape[-1] + 5
    base = load_c1(state, condition_dim, frames, device)
    path = ProtectedDinoPathDenoiser(
        base, 6, condition_dim, validation["dino_global"].shape[-1], frames,
    ).to(device)
    path.load_state_dict(path_state["model"])
    model = JointPathDeformationDiffusion(
        path, condition_dim,
        clean_path_condition=bool(checkpoint.get("clean_path_condition", False)),
        geometry_condition=bool(checkpoint.get("geometry_condition", False)),
        token_mean=state["token_mean"].to(device),
        token_scale=state["token_scale"].to(device),
    ).to(device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    deformation_scale = checkpoint["deformation_scale"].to(device)
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(161803)
    sums = {key: 0.0 for key in (
        "soft_first_deformation_rmse", "soft_best_deformation_rmse",
        "soft_first_direction_cosine", "soft_best_direction_cosine",
        "soft_first_amplitude", "soft_target_amplitude", "rigid_false_deformation",
        "soft_first_rebound", "soft_target_rebound", "rigid_first_rebound",
        "rigid_target_rebound", "soft_rotation", "rigid_rotation",
        "soft_com_rmse", "rigid_com_rmse", "penetration_fraction",
    )}
    counts = {"soft": 0, "rigid": 0, "points": 0}
    for start in range(0, len(validation["token"]), args.batch):
        source = {
            key: value[start:start + args.batch].to(device)
            for key, value in validation.items()
        }
        size = len(source["token"]); samples = args.samples
        batch = {key: repeat(value, samples) for key, value in source.items()}
        plan = null_plan_like(batch["support_condition"])
        cond = condition(batch, state, device, plan)
        inputs = {
            "condition": cond,
            "plane_token": batch["plane_features"],
            "plane_mask": batch["physics_boundary_mask"],
            "dino_global": batch["dino_global"],
            "point_reference": batch["point_reference"],
            "point_dino": batch["point_dino"],
            "point_valid": batch["point_valid"],
            "observed_com": batch["observed_com"],
            "observed_rotation": batch["observed_rotation"],
            "radius": batch["radius"],
            "physics_reference": batch["physics_reference"],
            "boundary_point": batch["physics_boundary_point"],
            "boundary_normal": batch["physics_boundary_normal"],
            "boundary_mask": batch["physics_boundary_mask"],
        }
        path_token, deformation_token = sample_joint(
            model, abar, inputs,
            (size * samples, frames, 6),
            (size * samples, frames, batch["point_reference"].shape[1], 3),
            generator,
        )
        token = path_token * state["token_scale"].to(device) + state["token_mean"].to(device)
        com, rotation, _ = decode_boundary_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["physics_boundary_mask"],
        )
        deformation = deformation_token * deformation_scale
        canonical = batch["point_reference"][:, None] * batch["radius"][:, None, None, None]
        rigid_position = com[:, :, None] + torch.einsum(
            "btni,btij->btnj", canonical, rotation,
        )
        if checkpoint.get("world_deformation", False):
            position = rigid_position + deformation * batch["radius"][:, None, None, None]
        else:
            position = com[:, :, None] + torch.einsum(
                "btni,btij->btnj",
                canonical + deformation * batch["radius"][:, None, None, None], rotation,
            )
        floor = batch["physics_boundary_point"][:, :1, 2]
        gap = (position[..., 2] - floor[:, None]) / batch["radius"][:, None, None]
        point_mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        contact = (gap.masked_fill(~point_mask, torch.inf).amin(-1) <= 0.02) & batch["valid"]
        generated_rebound = rebound(com, contact, batch["valid"], batch["radius"])
        generated_rebound = generated_rebound.reshape(size, samples)
        target_rebound = rebound(
            source["com"], source["physics_contact"], source["valid"], source["radius"],
        )

        deformation = deformation.reshape(size, samples, *deformation.shape[1:])
        target = source["deformation"][:, None]
        mask = (source["target_point_valid"] & source["point_valid"][:, None])[:, None]
        weight = mask[..., None].to(deformation.dtype)
        error = torch.sqrt(
            ((deformation - target).square() * weight).sum((2, 3, 4))
            / (weight.sum((2, 3, 4)).clamp_min(1) * 3)
        )
        dot = (deformation * target * weight).sum((2, 3, 4))
        norm = torch.sqrt(
            (deformation.square() * weight).sum((2, 3, 4))
            * (target.square() * weight).sum((2, 3, 4))
        ).clamp_min(1e-8)
        cosine = dot / norm
        amplitude = point_amplitude(
            deformation.reshape(size * samples, *deformation.shape[2:]),
            mask.expand(-1, samples, -1, -1).reshape(size * samples, *mask.shape[2:]),
        ).reshape(size, samples)
        target_amplitude = point_amplitude(
            source["deformation"], source["target_point_valid"] & source["point_valid"][:, None],
        )
        rotation = rotation.reshape(size, samples, *rotation.shape[1:])
        com = com.reshape(size, samples, *com.shape[1:])
        rotation_error = rotation_geodesic(rotation, source["rotation"][:, None]) * DEG
        rotation_error = (rotation_error * source["valid"][:, None]).sum(-1)
        rotation_error /= source["valid"].sum(-1, keepdim=True).clamp_min(1)
        com_error = torch.linalg.vector_norm(com - source["com"][:, None], dim=-1)
        com_rmse = torch.sqrt(
            (com_error.square() * source["valid"][:, None]).sum(-1)
            / source["valid"].sum(-1, keepdim=True).clamp_min(1)
        ) / source["radius"][:, None]
        first_gap = gap.reshape(size, samples, *gap.shape[1:])[:, 0]
        first_point_mask = point_mask.reshape(size, samples, *point_mask.shape[1:])[:, 0]
        penetration = ((first_gap < -0.01) & first_point_mask).sum((1, 2))
        penetration = penetration / first_point_mask.sum((1, 2)).clamp_min(1)
        for name, selector in (("soft", source["is_soft"]), ("rigid", ~source["is_soft"])):
            number = int(selector.sum()); counts[name] += number
            if not number: continue
            sums[f"{name}_first_rebound"] += float(generated_rebound[selector, 0].sum())
            sums[f"{name}_target_rebound"] += float(target_rebound[selector].sum())
            sums[f"{name}_rotation"] += float(rotation_error[selector, 0].sum())
            sums[f"{name}_com_rmse"] += float(com_rmse[selector, 0].sum())
        soft = source["is_soft"]
        if soft.any():
            sums["soft_first_deformation_rmse"] += float(error[soft, 0].sum())
            sums["soft_best_deformation_rmse"] += float(error[soft].amin(-1).sum())
            sums["soft_first_direction_cosine"] += float(cosine[soft, 0].sum())
            sums["soft_best_direction_cosine"] += float(cosine[soft].amax(-1).sum())
            sums["soft_first_amplitude"] += float(amplitude[soft, 0].sum())
            sums["soft_target_amplitude"] += float(target_amplitude[soft].sum())
        rigid = ~source["is_soft"]
        if rigid.any():
            sums["rigid_false_deformation"] += float(amplitude[rigid, 0].sum())
        sums["penetration_fraction"] += float(penetration.sum())
        counts["points"] += size
        print(f"  {min(start + size, len(validation['token']))}/{len(validation['token'])}", flush=True)
    result = {}
    for key, value in sums.items():
        divisor = counts["soft"] if key.startswith("soft") else (
            counts["rigid"] if key.startswith("rigid") else counts["points"]
        )
        result[key] = value / max(divisor, 1)
    result.update({
        "experiment": "E2_joint_sample_audit", "checkpoint": args.checkpoint,
        "samples": args.samples, "validation_episodes": len(validation["token"]),
        "inference": "joint unguided null-plan reverse diffusion; no oracle material/contact",
        "dino_condition": "scene_shuffled" if args.shuffle_dino else "matched",
        "sealed_test_used": False,
    })
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
