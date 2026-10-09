#!/usr/bin/env python3
"""Export diffusion predictions to the official trajectory-video NPZ contract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.data import dataset, load_manifest
from dino_mechanics_memory.model import centered_reference

from .render_inference import infer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", choices=("rotation", "se3"), required=True)
    parser.add_argument("--row", type=int, required=True)
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cached = payload[args.split][args.row]
    source = dataset(args.dataset, load_manifest(args.manifest), args.split,
                     families=("rigid",), seed=42)
    matching = [index for index, row in enumerate(source.rows)
                if row["episode_id"] == cached["scene"]]
    if len(matching) != 1:
        raise RuntimeError(f"expected one source row for {cached['scene']!r}, found {len(matching)}")
    source_index = matching[0]
    sample = source[source_index]
    _, sample_com, sample_rotation, error = infer(
        payload, checkpoint, args.arm, args.row, args.samples, torch.device(args.device)
    )
    best = int(error.argmin())
    reference, _, _ = centered_reference(sample["x1"][None], sample["input_mask"][None])
    reference = reference[0]

    def reconstruct(com: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        return com[:, None] + torch.einsum("ni,tij->tnj", reference, rotation)

    future = (
        sample["target"],
        reconstruct(cached["prior_com"], cached["prior_rotation"]),
        reconstruct(sample_com[0].cpu(), sample_rotation[0].cpu()),
        reconstruct(sample_com[best].cpu(), sample_rotation[best].cpu()),
    )
    prefix = torch.stack((sample["x0"], sample["x1"]))
    trajectories = torch.stack([torch.cat((prefix, value), 0) for value in future])
    active = torch.cat((
        sample["input_mask"][None].expand(2, -1), sample["target_mask"],
    ), 0)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        point_positions=trajectories.numpy().astype(np.float32, copy=False),
        point_active=active[None].expand(4, -1, -1).numpy(),
        times=np.arange(trajectories.shape[1], dtype=np.float32) * float(sample["dt"]),
    )
    provenance = {
        "format": "render_trajectory_video_direct_input_v1",
        "dataset": "realistic_rigid_v3",
        "split": args.split,
        "uid": cached["asset"],
        "episode_id": cached["scene"],
        "environment": sample["environment"],
        "source_rollout": int(source.rows[source_index]["rollout"]),
        "arm": args.arm,
        "labels": ["ground_truth", "deterministic_trunk", "diffusion_sample_1", "diffusion_oracle_best_of_8"],
        "sample_rotation_errors_degrees": [float(value) for value in error],
        "oracle_index": best,
        "shape": list(trajectories.shape),
        "sealed_test_used": False,
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"trajectory": str(output), **provenance}, indent=2))


if __name__ == "__main__":
    main()
