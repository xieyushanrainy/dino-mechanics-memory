#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.train_kubric import stack

from .core import decode_wrench_recurrence, make_wrench_targets


def score(data, gravity, enforce_nonnegative_normal, coupled_torque=False):
    com, rotation, velocity, omega = decode_wrench_recurrence(
        data["token"], data["observed_com"], data["observed_rotation"], data["radius"],
        data["physics_boundary_normal"], data["oracle_contact"], gravity,
        enforce_nonnegative_normal,
        data["physics_reference"], data["physics_boundary_point"], coupled_torque,
    )
    valid = data["valid"]
    com_error = torch.linalg.vector_norm(com - data["com"], dim=-1) / data["radius"][:, None]
    rotation_error = rotation_geodesic(rotation, data["rotation"]) * 180 / math.pi
    free = (~data["oracle_contact"].any(-1)) & valid
    linear_residual = torch.linalg.vector_norm(data["net_linear_impulse"], dim=-1)
    angular_residual = torch.linalg.vector_norm(data["net_angular_impulse"], dim=-1)
    return {
        "com_error_radius_mean": float((com_error * valid).sum() / valid.sum()),
        "com_error_radius_p95": float(com_error[valid].quantile(0.95)),
        "rotation_error_deg_mean": float((rotation_error * valid).sum() / valid.sum()),
        "rotation_error_deg_p95": float(rotation_error[valid].quantile(0.95)),
        "free_linear_residual_mean": float(linear_residual[free].mean()),
        "free_linear_residual_p95": float(linear_residual[free].quantile(0.95)),
        "free_angular_residual_mean": float(angular_residual[free].mean()),
        "free_angular_residual_p95": float(angular_residual[free].quantile(0.95)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--output", default="runs/impulse_recurrence_diffusion_v1/R0_audit.json")
    parser.add_argument("--coupled-torque", action="store_true")
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, gravity = make_wrench_targets(
        stack(payload["train"], True), coupled_torque=args.coupled_torque
    )
    validation, _ = make_wrench_targets(
        stack(payload["validation"], True), gravity, args.coupled_torque
    )
    report = {
        "probe": "impulse_recurrence_oracle_reconstruction_v1",
        "gravity_radius_per_frame2": gravity.tolist(),
        "coupled_torque": args.coupled_torque,
        "train": score(train, gravity, True, args.coupled_torque),
        "validation": score(validation, gravity, True, args.coupled_torque),
        "sealed_test_used": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
