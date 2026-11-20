#!/usr/bin/env python3
"""E14a: audit whether contact-patch moments support a learnable wrench target."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .train_joint import prepare_joint


def rotation_vector(rotation: torch.Tensor) -> torch.Tensor:
    """Stable SO(3) logarithm for relative rotations (..., 3, 3)."""
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(((trace - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6))
    skew = torch.stack((
        rotation[..., 2, 1] - rotation[..., 1, 2],
        rotation[..., 0, 2] - rotation[..., 2, 0],
        rotation[..., 1, 0] - rotation[..., 0, 1],
    ), -1)
    scale = angle / (2 * torch.sin(angle)).clamp_min(1e-5)
    return skew * scale[..., None]


def summarize(value: torch.Tensor) -> dict:
    value = value[torch.isfinite(value)].float()
    if not len(value):
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {
        "n": int(len(value)), "mean": float(value.mean()),
        "median": float(value.median()),
        "p10": float(value.quantile(.1)), "p90": float(value.quantile(.9)),
    }


def audit(rows, patch_tolerance: float, contact_tolerance: float) -> dict:
    data = prepare_joint(rows)
    reference = data["point_reference"].float()
    radius = data["radius"].float().clamp_min(1e-6)
    local = (reference[:, None] + data["deformation"].float()) * radius[:, None, None, None]
    world_relative = torch.einsum("btni,btij->btnj", local, data["rotation"].float())
    world = data["com"][:, :, None] + world_relative
    valid_point = data["point_valid"][:, None] & data["target_point_valid"]
    floor = data["physics_boundary_point"][:, 0, 2].float()
    gap = (world[..., 2] - floor[:, None, None]) / radius[:, None, None]
    gap = gap.masked_fill(~valid_point, torch.inf)
    minimum = gap.amin(-1)
    active = (minimum <= contact_tolerance) & data["valid"]
    patch = valid_point & (gap <= minimum[..., None] + patch_tolerance) & active[..., None]
    count = patch.sum(-1)
    weight = patch.float() / count.clamp_min(1)[..., None]
    centroid_local = torch.einsum("btn,btni->bti", weight, local)
    centered = local - centroid_local[:, :, None]
    covariance = torch.einsum("btn,btni,btnj->btij", weight, centered, centered)
    covariance = covariance / radius[:, None, None, None].square()
    eigenvalue = torch.linalg.eigvalsh(covariance).clamp_min(0)
    area_proxy = torch.sqrt((eigenvalue[..., -1] * eigenvalue[..., -2]).clamp_min(0))

    com = data["com"].float()
    velocity = com[:, 1:] - com[:, :-1]
    delta_velocity = velocity[:, 1:] - velocity[:, :-1]
    relative = torch.einsum(
        "btji,btjk->btik", data["rotation"][:, :-1].float(), data["rotation"][:, 1:].float(),
    )
    omega = rotation_vector(relative)
    delta_omega_body = omega[:, 1:] - omega[:, :-1]
    delta_omega = torch.einsum(
        "btij,btj->bti", data["rotation"][:, 1:-1].float(), delta_omega_body,
    )

    center_valid = data["valid"][:, 1:-1]
    center_active = active[:, 1:-1] & center_valid
    air = (~active[:, 1:-1]) & center_valid
    gravity = []
    for episode in range(len(rows)):
        sample = delta_velocity[episode, air[episode], 2]
        gravity.append(sample.median() if len(sample) else delta_velocity[episode, :, 2].median())
    gravity = torch.stack(gravity)
    normal_impulse = (delta_velocity[..., 2] - gravity[:, None]).clamp_min(0)

    pressure_center = torch.einsum("btn,btni->bti", weight, world_relative)
    normal = torch.tensor([0., 0., 1.])
    torque = torch.linalg.cross(
        pressure_center[:, 1:-1], normal.expand_as(pressure_center[:, 1:-1]),
    ) * normal_impulse[..., None]
    # Point-mass inertia about COM. Scale is immaterial for the direction audit.
    r = world_relative[:, 1:-1]
    eye = torch.eye(3)[None, None, None]
    inertia = (
        (r.square().sum(-1)[..., None, None] * eye - r[..., :, None] * r[..., None, :])
        * valid_point[:, 1:-1, :, None, None]
    ).sum(2) / valid_point[:, 1:-1].sum(-1).clamp_min(1)[..., None, None]
    angular_momentum_change = torch.einsum("btij,btj->bti", inertia, delta_omega)
    torque_norm = torch.linalg.vector_norm(torque, dim=-1)
    angular_norm = torch.linalg.vector_norm(angular_momentum_change, dim=-1)
    cosine = (torque * angular_momentum_change).sum(-1) / (torque_norm * angular_norm).clamp_min(1e-8)
    informative = center_active & (normal_impulse > normal_impulse[center_active].median() * .1 if center_active.any() else False)

    centroid_step = torch.linalg.vector_norm(
        centroid_local[:, 1:] / radius[:, None, None] - centroid_local[:, :-1] / radius[:, None, None], dim=-1,
    )
    consecutive = active[:, 1:] & active[:, :-1] & data["valid"][:, 1:]
    covariance_rank2 = (eigenvalue[..., -2] > 1e-4) & active
    torque_mag = torque_norm[informative]
    angular_mag = angular_norm[informative]
    correlation = float(np.corrcoef(torque_mag.numpy(), angular_mag.numpy())[0, 1]) if len(torque_mag) > 2 else None
    return {
        "episodes": len(rows),
        "contact_frames": int(active.sum()),
        "contact_frame_rate": float(active.sum() / data["valid"].sum()),
        "patch_point_count": summarize(count[active]),
        "patch_area_proxy_r2": summarize(area_proxy[active]),
        "patch_rank2_fraction": float(covariance_rank2.sum() / active.sum().clamp_min(1)),
        "patch_centroid_step_r": summarize(centroid_step[consecutive]),
        "normal_impulse_proxy": summarize(normal_impulse[center_active]),
        "positive_impulse_fraction": float((normal_impulse[center_active] > 1e-5).float().mean()) if center_active.any() else None,
        "torque_angular_impulse_cosine": summarize(cosine[informative]),
        "torque_angular_magnitude_correlation": correlation,
        "angular_change_contact": summarize(angular_norm[center_active]),
        "angular_change_air": summarize(angular_norm[air]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E14a_patch_wrench_target_audit.json")
    parser.add_argument("--patch-tolerance", type=float, default=.03)
    parser.add_argument("--contact-tolerance", type=float, default=.05)
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    report = {
        "experiment": "E14a_contact_patch_and_wrench_target_feasibility",
        "patch_definition": "points within tolerance of the frame minimum floor gap",
        "impulse_definition": "positive vertical COM acceleration above the episode airborne median",
        "units": "per-frame impulse proxy; patch moments are normalized by object radius",
        "train": audit(payload["train"], args.patch_tolerance, args.contact_tolerance),
        "validation": audit(payload["validation"], args.patch_tolerance, args.contact_tolerance),
        "sealed_test_used": False,
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
