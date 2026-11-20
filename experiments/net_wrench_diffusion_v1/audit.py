#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from .core import decode_net_wrench, make_net_targets


def score(data, gravity):
    com, rotation, _, _ = decode_net_wrench(
        data["token"], data["observed_com"], data["observed_rotation"],
        data["radius"], gravity,
    )
    valid = data["valid"]
    com_error = torch.linalg.vector_norm(com - data["com"], dim=-1) / data["radius"][:, None]
    rotation_error = rotation_geodesic(rotation, data["rotation"]) * 180 / math.pi
    return {
        "com_error_radius_mean": float((com_error * valid).sum() / valid.sum()),
        "com_error_radius_p95": float(com_error[valid].quantile(0.95)),
        "rotation_error_deg_mean": float((rotation_error * valid).sum() / valid.sum()),
        "rotation_error_deg_p95": float(rotation_error[valid].quantile(0.95)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--output", default="runs/net_wrench_diffusion_v1/N0_audit.json")
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, gravity = make_net_targets(stack(payload["train"], True))
    validation, _ = make_net_targets(stack(payload["validation"], True), gravity)
    report = {
        "probe": "net_wrench_representation_audit_v1", "gravity": gravity.tolist(),
        "train": score(train, gravity), "validation": score(validation, gravity),
        "sealed_test_used": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
