#!/usr/bin/env python3
"""E14: has the model learned that the physics is rotation-symmetric?

Decides whether rotation augmentation is worth building, before any is written.

Augmentation does not fight chaos -- the outcome is exactly as unpredictable
after augmenting as before. What it addresses is different: nothing tells the
model that the dynamics are symmetric about the gravity axis, so it may be
learning "box strikes the floor while yawed 30 degrees" and "yawed 40 degrees"
as separate cases, spending scarce data on the same physics viewed from a
different angle. With ~99 rigid training objects that would be expensive.

Whether it actually is happening is measurable without training anything.

METHOD
Rotate a whole scene about the gravity axis by theta -- the observed clouds,
the ground truth, and the boundary planes. Gravity is along z, so it is
unchanged and the physics is identical up to that rotation. The canonical rest
geometry (`reference`, `rest_edge_vectors`) is intrinsic to the object and is
deliberately NOT rotated; rotating the world while holding the canonical frame
fixed is exactly what the augmentation would do.

In row-vector convention, if every world point maps p -> p @ Rz then the pose
rotation transforms by conjugation:

    R_new = Rz^T @ R @ Rz          com_new = com @ Rz

An equivariant model would satisfy those exactly. The error against them is the
capacity it is currently spending on orientation.

READING IT
  error near zero                -> the symmetry is already learned; augmenting
                                    adds little and the effort is better spent
                                    elsewhere.
  error comparable to the model's
  own 44.6 deg rotation error    -> the symmetry is NOT learned; the model is
                                    treating rotated copies as unrelated, and
                                    augmentation is real extra signal.

Validation only; no weights are modified; the sealed test is never loaded.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference

from ..train import build_model, load_experiment_checkpoint

DEG = 180.0 / math.pi
# Rotations about the gravity axis. 0 is a sanity check and must give exactly 0.
ANGLES = (0.0, 15.0, 45.0, 90.0, 180.0)
# World-frame tensors. Everything else -- canonical reference, rest edge
# geometry, masks, dt, gravity (along z) -- is unaffected by a z rotation.
WORLD_POINTS = ("x0", "x1", "target", "boundary_point")
WORLD_VECTORS = ("boundary_normal", "boundary_velocity")


def z_rotation(degrees: float, device, dtype) -> torch.Tensor:
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    return torch.tensor(
        [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]],
        device=device, dtype=dtype,
    )


def rotate_scene(batch: dict, rotation: torch.Tensor) -> dict:
    """Rotate every world-frame quantity; leave canonical geometry alone."""
    rotated = dict(batch)
    for key in WORLD_POINTS + WORLD_VECTORS:
        if key in batch and torch.is_tensor(batch[key]):
            rotated[key] = batch[key] @ rotation
    return rotated


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--family", default="rigid",
                        choices=("rigid", "soft_body", "all"))
    parser.add_argument("--episodes", type=int, default=64)
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    model = build_model(config, device)
    state = load_experiment_checkpoint(model, args.checkpoint, device)
    model.eval()

    families = None if args.family == "all" else (args.family,)
    episodes = dataset(args.dataset, manifest, "validation",
                       families=families, seed=state["seed"])

    rows = defaultdict(lambda: defaultdict(list))
    seen = 0
    with torch.inference_mode():
        for index, sample in enumerate(episodes):
            if seen >= args.episodes:
                break
            stride = max(len(episodes) // args.episodes, 1)
            if index % stride:
                continue
            seen += 1
            batch = {
                key: (value[None].to(device) if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            targets, _ = targets_and_stages(batch)
            _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
            valid = targets.valid_rotation & batch["target_mask"].any(2)
            divisor = valid.sum().clamp_min(1)

            base = model(**model_inputs(batch))
            base_rotation, base_com = base.rotation, base.com
            reference_error = float(
                (rotation_geodesic(base_rotation, targets.rotation) * DEG * valid
                 ).sum() / divisor
            )
            rows["model"]["rotation_error"].append(reference_error)

            for degrees in ANGLES:
                spin = z_rotation(degrees, device, base_rotation.dtype)
                turned = model(**model_inputs(rotate_scene(batch, spin)))
                # Equivariance would give exactly these.
                expected_rotation = spin.transpose(-1, -2) @ base_rotation @ spin
                expected_com = base_com @ spin
                rotation_gap = float(
                    (rotation_geodesic(turned.rotation, expected_rotation)
                     * DEG * valid).sum() / divisor
                )
                com_gap = float(
                    (torch.linalg.vector_norm(turned.com - expected_com, dim=-1)
                     * valid).sum() / divisor / radius.mean()
                )
                rows[f"{degrees:g}"]["rotation_equivariance_error"].append(rotation_gap)
                rows[f"{degrees:g}"]["com_equivariance_error"].append(com_gap)
            if seen % 16 == 0:
                print(f"  {seen} episodes", flush=True)

    report = {
        "probe": "e14_equivariance",
        "split": "validation",
        "family": args.family,
        "episodes": seen,
        "sealed_test_used": False,
        "model_rotation_error_degrees": (
            sum(rows["model"]["rotation_error"]) / max(seen, 1)
        ),
        "by_angle": {
            key: {
                metric: sum(values) / len(values)
                for metric, values in metrics.items()
            }
            for key, metrics in rows.items() if key != "model"
        },
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    own = report["model_rotation_error_degrees"]
    print(f"\nmodel's own rotation error: {own:.2f} deg "
          f"({seen} {args.family} episodes)")
    print(f"\n{'z rotation':>11} {'rot equivariance err':>21} {'as % of own err':>16} "
          f"{'com err (radii)':>16}")
    print("-" * 68)
    for degrees in ANGLES:
        row = report["by_angle"][f"{degrees:g}"]
        gap = row["rotation_equivariance_error"]
        print(f"{degrees:>10.0f}d {gap:>21.2f} {gap / max(own, 1e-9):>15.0%} "
              f"{row['com_equivariance_error']:>16.3f}")
    print("\n0 degrees must be exactly 0; anything else is a bug in the probe.")
    print("Large errors at other angles mean the symmetry is NOT learned, so")
    print("augmentation supplies real signal. Near-zero means it already is.")


if __name__ == "__main__":
    main()
