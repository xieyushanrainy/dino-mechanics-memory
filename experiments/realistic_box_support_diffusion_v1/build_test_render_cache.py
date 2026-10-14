#!/usr/bin/env python3
"""Build an explicitly authorized cache for selected or all sealed-test rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest
from experiments.diffusion_rigid_trace_v1.augment_physics_cache import augment
from experiments.diffusion_rigid_trace_v1.prepare_realistic import prepare
from experiments.rotation_rigid_prior_twopass_v1.probes.e15_mixture_head import build


def parse_indices(value: str) -> list[int]:
    result = [int(item) for item in value.split(",") if item.strip()]
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("--indices must be distinct comma-separated integers")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--indices", type=parse_indices)
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--config", default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--trunk", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--acknowledge-sealed-test", action="store_true")
    args = parser.parse_args()
    if not args.acknowledge_sealed_test:
        raise ValueError("render-only test cache requires --acknowledge-sealed-test")

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    pool = dataset(
        args.dataset, manifest, "test", families=("rigid",), seed=42,
        allow_sealed_test=True,
    )
    indices = list(range(len(pool))) if args.all else args.indices
    if min(indices) < 0 or max(indices) >= len(pool):
        raise ValueError(f"test index outside [0, {len(pool) - 1}]")
    samples = [pool[index] for index in indices]
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    trunk = build(config, device, 1, config.model.blocks, "kabsch")
    trunk.load_state_dict(
        torch.load(args.trunk, map_location=device, weights_only=False)["model"], strict=True,
    )
    trunk.eval()
    for parameter in trunk.parameters():
        parameter.requires_grad_(False)
    rows = prepare(samples, trunk, device, "test-render")
    augment(rows, samples, 512, "test-render")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "test": rows,
        "source_test_indices": indices,
        "frames": rows[0]["rotation"].shape[0],
        "manifest": args.manifest,
        "sealed_test_used": True,
        "purpose": ("user-authorized full test audit" if args.all
                    else "user-authorized qualitative rendering"),
        "inference_target_leakage": False,
    }, output)
    print(json.dumps({
        "output": str(output), "rows": len(rows), "source_test_indices": indices,
        "scenes": [row["scene"] for row in rows],
    }, indent=2))


if __name__ == "__main__":
    main()
