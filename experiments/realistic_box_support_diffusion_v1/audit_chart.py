#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from experiments.realistic_box_support_diffusion_v1.core import (
    decode_boundary_chart,
    encode_boundary_chart,
    signed_plane_minimum,
)


def audit(rows: list[dict]) -> dict:
    data = encode_boundary_chart(stack(rows, True))
    com, rotation, feasible = decode_boundary_chart(
        data["token"], data["observed_com"], data["observed_rotation"], data["radius"],
        data["physics_reference"], data["physics_boundary_point"],
        data["physics_boundary_normal"], data["physics_boundary_mask"],
    )
    valid = data["valid"]
    com_error = torch.linalg.vector_norm(com - data["com"], dim=-1)
    gap = signed_plane_minimum(
        com, rotation, data["physics_reference"], data["physics_boundary_point"],
        data["physics_boundary_normal"], data["physics_boundary_mask"], data["radius"],
    )
    active = gap <= 0.02
    active_count = active.sum(-1)
    environments = Counter(row["scene"].split("__")[1] for row in rows)
    return {
        "episodes": len(rows),
        "environments": dict(environments),
        "maximum_reconstruction_error_m": float(com_error[valid].max()),
        "mean_reconstruction_error_m": float(com_error[valid].mean()),
        "minimum_decoded_signed_gap_radius": float(gap[valid].min()),
        "infeasible_frame_fraction": float((~feasible & valid).sum() / valid.sum()),
        "contact_frame_fraction": float(((active_count >= 1) & valid).sum() / valid.sum()),
        "multi_plane_contact_frame_fraction": float(((active_count >= 2) & valid).sum() / valid.sum()),
        "episodes_with_multi_plane_contact": int(((active_count >= 2) & valid).any(-1).sum()),
    }


def resized_box_audit(rows: list[dict], scale: float) -> dict:
    data = encode_boundary_chart(stack(rows, True))
    point = data["physics_boundary_point"] * scale
    com, rotation, feasible = decode_boundary_chart(
        data["token"], data["observed_com"], data["observed_rotation"], data["radius"],
        data["physics_reference"], point, data["physics_boundary_normal"],
        data["physics_boundary_mask"],
    )
    gap = signed_plane_minimum(
        com, rotation, data["physics_reference"], point,
        data["physics_boundary_normal"], data["physics_boundary_mask"], data["radius"],
    )
    valid = data["valid"]
    return {
        "scale": scale,
        "minimum_decoded_signed_gap_radius": float(gap[valid].min()),
        "infeasible_frame_fraction": float((~feasible & valid).sum() / valid.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--output", default="runs/realistic_box_support_diffusion_v1/B0_chart_audit.json")
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train_box = [row for row in payload["train"] if "__box__" in row["scene"]]
    validation_box = [row for row in payload["validation"] if "__box__" in row["scene"]]
    result = {
        "experiment": "B0_boundary_chart_audit",
        "chart": "axis_aligned_free_one_sided_bounded_v1",
        "sealed_test_used": False,
        "train": audit(payload["train"]),
        "train_floor": audit([row for row in payload["train"] if "__floor__" in row["scene"]]),
        "train_box": audit(train_box),
        "validation": audit(payload["validation"]),
        "validation_floor": audit([
            row for row in payload["validation"] if "__floor__" in row["scene"]
        ]),
        "validation_box": audit(validation_box),
        "counterfactual_validation_box": [
            resized_box_audit(validation_box, scale) for scale in (0.8, 1.25)
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
