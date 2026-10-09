#!/usr/bin/env python3
"""Add sampled rigid geometry, boundaries, and contact/rest masks to a cache."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dino_mechanics_memory.contact_corrector import point_plane_distance
from dino_mechanics_memory.data import dataset, load_manifest
from dino_mechanics_memory.model import centered_reference


def augment(rows: list[dict], pool, points: int, label: str) -> None:
    if len(rows) != len(pool):
        raise RuntimeError(f"{label}: cache/pool length mismatch: {len(rows)} != {len(pool)}")
    for index, row in enumerate(rows):
        sample = pool[index]
        if row["asset"] != sample["uid"] or row["scene"] != sample["episode_id"]:
            raise RuntimeError(f"{label}: alignment mismatch at row {index}")
        active = sample["input_mask"].nonzero().flatten()
        if len(active) > points:
            # Fixed, order-preserving coverage of the persistent point set.
            selected = active[torch.linspace(0, len(active) - 1, points).round().long()]
        else:
            selected = active
        reference, _, _ = centered_reference(
            sample["x1"][None], sample["input_mask"][None]
        )
        boundary_mask = sample["boundary_mask"].bool()
        boundary_point = sample["boundary_point"]
        boundary_normal = sample["boundary_normal"]
        target_distance = point_plane_distance(
            sample["target"][None], boundary_point[None], boundary_normal[None]
        )[0]
        valid = sample["target_mask"][..., None] & boundary_mask[None, None, :]
        target_minimum = target_distance.masked_fill(~valid, torch.inf).amin((1, 2))
        radius = row["radius"].clamp_min(1e-6)
        contact = target_minimum <= 0.02 * radius
        target_com = row["com"]
        previous = torch.cat((row["observed_com"][None], target_com[:-1]), 0)
        speed = torch.linalg.vector_norm(target_com - previous, dim=-1) / radius
        candidate = contact & (speed <= 0.01) & row["valid"]
        persistent = candidate.clone()
        if len(candidate) >= 3:
            persistent[:2] = False
            persistent[2:] &= candidate[1:-1] & candidate[:-2]
        # Dataset examples retain their natural boundary count (one floor or a
        # six-plane box).  Cache a fixed width so examples can be stacked; the
        # padded planes are inert because their mask entries remain false.
        padded_point = torch.zeros(6, 3, dtype=boundary_point.dtype)
        padded_normal = torch.zeros(6, 3, dtype=boundary_normal.dtype)
        padded_mask = torch.zeros(6, dtype=torch.bool)
        count = boundary_point.shape[0]
        padded_point[:count] = boundary_point
        padded_normal[:count] = boundary_normal
        padded_mask[:count] = boundary_mask
        row.update({
            "physics_reference": reference[0, selected].cpu(),
            "physics_boundary_point": padded_point.cpu(),
            "physics_boundary_normal": padded_normal.cpu(),
            "physics_boundary_mask": padded_mask.cpu(),
            "physics_contact": contact.cpu(),
            "physics_rest": persistent.cpu(),
        })
        if (index + 1) % 250 == 0:
            print(f"  {label} {index + 1}/{len(rows)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--points", type=int, default=512)
    args = parser.parse_args()
    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    manifest = load_manifest(args.manifest)
    for split in ("train", "validation"):
        pool = dataset(args.dataset, manifest, split, families=("rigid",), seed=42)
        augment(payload[split], pool, args.points, split)
    payload["physics_points"] = args.points
    payload["physics_cache_version"] = 1
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
