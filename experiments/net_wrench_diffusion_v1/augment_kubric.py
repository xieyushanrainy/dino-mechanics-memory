#!/usr/bin/env python3
import argparse
from pathlib import Path

import torch

from dino_mechanics_memory.model import centered_reference
from experiments.kubric_multiobject_v1.kubric_data import KubricObjects


def augment(rows, pool, points, label):
    if len(rows) != len(pool):
        raise RuntimeError(f"{label}: {len(rows)} cached rows != {len(pool)} dataset rows")
    for index, (row, sample) in enumerate(zip(rows, pool)):
        if row["asset"] != sample["asset"] or str(row["scene"]) != str(sample["scene"]):
            raise RuntimeError(f"{label}: alignment mismatch at {index}")
        active = sample["input_mask"].nonzero().flatten()
        selected = active[torch.linspace(0, len(active) - 1, points).round().long()]
        reference, _, _ = centered_reference(sample["x1"][None], sample["input_mask"][None])
        reference = reference[0, selected]
        # The legacy Kubric diffusion cache averaged all 2,048 padded target
        # slots.  Geometry, observed COM and radius use active points, so use
        # the same convention for future COM in physics-aware experiments.
        target_count = sample["target_mask"].sum(1, keepdim=True).clamp_min(1)
        row["com"] = (
            sample["target"] * sample["target_mask"][..., None]
        ).sum(1) / target_count
        boundary_point = torch.zeros(6, 3)
        boundary_normal = torch.zeros(6, 3)
        boundary_mask = torch.zeros(6, dtype=torch.bool)
        count = len(sample["boundary_point"])
        boundary_point[:count] = sample["boundary_point"]
        boundary_normal[:count] = sample["boundary_normal"]
        boundary_mask[:count] = sample["boundary_mask"].bool()
        normal = torch.nn.functional.normalize(sample["boundary_normal"], dim=-1)
        distance = (
            (sample["target"][:, :, None] - sample["boundary_point"][None, None])
            * normal[None, None]
        ).sum(-1)
        valid = sample["target_mask"][..., None] & sample["boundary_mask"][None, None].bool()
        minimum = distance.masked_fill(~valid, torch.inf).amin((1, 2))
        contact = minimum <= 0.02 * row["radius"].clamp_min(1e-6)
        previous = torch.cat((row["observed_com"][None], row["com"][:-1]), 0)
        speed = torch.linalg.vector_norm(row["com"] - previous, dim=-1) / row["radius"].clamp_min(1e-6)
        candidate = contact & (speed <= 0.01) & row["valid"]
        rest = candidate.clone()
        if len(rest) >= 3:
            rest[:2] = False
            rest[2:] &= candidate[1:-1] & candidate[:-2]
        row.update({
            "physics_reference": reference.cpu(),
            "physics_boundary_point": boundary_point,
            "physics_boundary_normal": boundary_normal,
            "physics_boundary_mask": boundary_mask,
            "physics_contact": contact.cpu(), "physics_rest": rest.cpu(),
            "physics_active_fraction": torch.tensor(
                float(sample["input_mask"].sum()) / sample["input_mask"].numel()
            ),
        })
        if (index + 1) % 250 == 0:
            print(f"{label} {index + 1}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="runs/diffusion_rigid_trace_v1/kubric_full_cache_identity.pt")
    parser.add_argument("--output", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--points", type=int, default=512)
    args = parser.parse_args()
    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    for split in ("train", "validation"):
        pool = KubricObjects(
            args.root, split, observed_frames=2, predict_from=payload["predict_from"], limit=0
        )
        augment(payload[split], pool, args.points, split)
    payload["physics_points"] = args.points
    payload["physics_cache_version"] = 1
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
