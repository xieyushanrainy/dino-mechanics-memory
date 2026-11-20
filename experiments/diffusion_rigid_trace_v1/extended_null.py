#!/usr/bin/env python3
"""Matched-spread random-jitter control for cached diffusion evaluations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic


DEG = 180.0 / math.pi


def axis_angle(axis: torch.Tensor, angle: float) -> torch.Tensor:
    """Column-vector Rodrigues matrix; callers transpose for row-vector poses."""
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack((
        torch.stack((zero, -z, y), -1),
        torch.stack((z, zero, -x), -1),
        torch.stack((-y, x, zero), -1),
    ), -2)
    eye = torch.eye(3, dtype=axis.dtype, device=axis.device).expand(axis.shape[0], -1, -1)
    return (math.cos(angle) * eye + math.sin(angle) * cross
            + (1.0 - math.cos(angle)) * axis[..., :, None] * axis[..., None, :])


@torch.no_grad()
def evaluate(rows: list[dict], magnitudes: list[float], heads: int, seed: int) -> list[dict]:
    prior = torch.stack([row["prior_rotation"] for row in rows]).float()
    truth = torch.stack([row["rotation"] for row in rows]).float()
    valid = torch.stack([row["valid"] for row in rows]).bool()
    count = valid.sum(-1).clamp_min(1)
    single_episode = (rotation_geodesic(prior, truth) * DEG * valid).sum(-1) / count
    results = []
    for magnitude in magnitudes:
        generator = torch.Generator().manual_seed(seed)
        if magnitude == 0:
            best_episode = single_episode
            spread_episode = torch.zeros_like(single_episode)
        else:
            # Independent random directions for every episode and candidate, as
            # in K6, but vectorised over the complete validation population.
            axes = torch.randn(len(rows), heads, 3, generator=generator)
            axes = torch.nn.functional.normalize(axes, dim=-1)
            delta = axis_angle(axes.reshape(-1, 3), math.radians(magnitude))
            delta = delta.reshape(len(rows), heads, 3, 3)
            candidates = prior[:, None] @ delta[:, :, None].transpose(-1, -2)
            error = rotation_geodesic(candidates, truth[:, None]) * DEG
            per_candidate = (error * valid[:, None]).sum(-1) / count[:, None]
            best_episode = per_candidate.min(1).values
            final = candidates[:, :, -1]
            pair = rotation_geodesic(final[:, :, None], final[:, None, :]) * DEG
            off_diagonal = ~torch.eye(heads, dtype=torch.bool)
            spread_episode = pair[:, off_diagonal].mean(-1)
        result = {
            "jitter_degrees": magnitude,
            "spread_degrees": float(spread_episode.mean()),
            "best_of_k_degrees": float(best_episode.mean()),
            "single_head_degrees": float(single_episode.mean()),
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-label", required=True)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--magnitudes", default="0,30,45,60,75,90,105,120,135,150,165,180")
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    rows = evaluate(payload["validation"], [float(x) for x in args.magnitudes.split(",")],
                    args.heads, args.seed)
    report = {
        "probe": "matched_spread_random_jitter_null_v1",
        "dataset": args.dataset_label,
        "validation_episodes": len(payload["validation"]),
        "heads": args.heads,
        "seed": args.seed,
        "sealed_test_used": False,
        "rows": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
