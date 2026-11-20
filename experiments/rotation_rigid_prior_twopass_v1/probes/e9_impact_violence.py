#!/usr/bin/env python3
"""E9: is rotation more predictable when the impact is gentler?

This tests the friction hypothesis on data that already exists, instead of
regenerating the dataset. If raising floor friction would help, it would help by
making impacts less violent and settling faster -- so predictability should
already be visibly higher on the gentler impacts in the current data.

Method, no training beyond one forward pass of the frozen baseline:

  * score each episode's impact violence from GROUND TRUTH only -- normal
    approach speed at first contact, number of separate contact episodes, and
    peak post-contact angular speed;
  * stratify episodes into quartiles by each measure;
  * per stratum report the trained model's rotation error, the error of
    predicting no rotation, and the GAP between them.

The gap is the quantity that matters, not the raw error. Violent impacts may
simply have larger rotations, which inflates both the model's error and the
identity baseline's. Only if the *gap* is wider on gentle impacts is rotation
genuinely more predictable there.

Reading the result:

  * gap clearly wider on gentle impacts -> chaos at impact is the limiting
    factor, and raising friction would plausibly move the ceiling E6 measured.
    That justifies the cost of regenerating the dataset.
  * gap roughly flat across strata -> impact violence is not what limits
    predictability, and higher friction would not rescue it. Saves a full
    regeneration and retrain.

Validation only; the sealed test is never opened.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import point_plane_distance
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference

from ..train import build_model, load_experiment_checkpoint

DEG = 180.0 / torch.pi
CONTACT_THRESHOLD = 0.02
MEASURES = ("approach_speed", "contact_episodes", "peak_post_angular_speed")


def violence(batch, radius) -> tuple[dict, int]:
    """Ground-truth impact violence measures, and the first contact frame."""
    distance = point_plane_distance(
        batch["target"], batch["boundary_point"],
        F.normalize(batch["boundary_normal"], dim=-1, eps=1e-8),
    )
    valid = batch["target_mask"][..., None] & batch["boundary_mask"][:, None, None, :]
    nearest = distance.masked_fill(~valid, torch.inf).amin((2, 3)) / radius[:, None]
    touching = (nearest <= CONTACT_THRESHOLD)[0]
    frames = touching.shape[0]
    hits = torch.nonzero(touching)
    contact = int(hits[0]) if hits.numel() else frames

    com = (batch["target"] * batch["target_mask"][..., None]).sum(2)
    com = com / batch["target_mask"].sum(2, keepdim=True).clamp_min(1)
    speed = torch.linalg.vector_norm(
        com[:, 1:] - com[:, :-1], dim=-1,
    )[0] / radius[0]

    approach = float(speed[max(contact - 1, 0)]) if contact < frames else 0.0
    # Separate contact episodes: rising edges of the touching flag.
    episodes = int(
        (touching[1:] & ~touching[:-1]).sum() + (1 if bool(touching[0]) else 0)
    )
    targets, _ = targets_and_stages(batch)
    relative = (
        targets.rotation[:, :-1].transpose(-1, -2) @ targets.rotation[:, 1:]
    )
    eye = torch.eye(
        3, device=relative.device, dtype=relative.dtype,
    ).expand_as(relative)
    angular = (rotation_geodesic(eye, relative) * DEG)[0]
    post = angular[contact:] if contact < angular.shape[0] else angular[:0]
    peak = float(post.max()) if post.numel() else 0.0
    return {
        "approach_speed": approach,
        "contact_episodes": float(episodes),
        "peak_post_angular_speed": peak,
    }, contact


def quartile_labels(values: list[float]) -> list[str]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    labels = [""] * len(values)
    for rank, index in enumerate(order):
        labels[index] = f"Q{min(4, 1 + rank * 4 // max(len(values), 1))}"
    return labels


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--family", default="rigid",
                        choices=("rigid", "soft_body", "all"))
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

    rows = []
    with torch.inference_mode():
        for index, sample in enumerate(episodes):
            batch = {
                key: (value[None].to(device) if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            targets, _ = targets_and_stages(batch)
            _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
            measures, contact = violence(batch, radius)
            output = model(**model_inputs(batch))
            valid = targets.valid_rotation & batch["target_mask"].any(2)
            divisor = valid.sum().clamp_min(1)
            identity = torch.eye(
                3, device=device, dtype=targets.rotation.dtype,
            ).expand_as(targets.rotation)
            model_error = float(
                (rotation_geodesic(output.rotation, targets.rotation) * DEG * valid
                 ).sum() / divisor
            )
            identity_error = float(
                (rotation_geodesic(identity, targets.rotation) * DEG * valid
                 ).sum() / divisor
            )
            rows.append({
                **measures,
                "contact_frame": contact,
                "model_error": model_error,
                "identity_error": identity_error,
                "gap": identity_error - model_error,
            })
            if (index + 1) % 50 == 0:
                print(f"  {index + 1} episodes", flush=True)

    report = {
        "probe": "e9_impact_violence",
        "split": "validation",
        "family": args.family,
        "sealed_test_used": False,
        "episodes": len(rows),
        "overall": {
            key: sum(r[key] for r in rows) / len(rows)
            for key in ("model_error", "identity_error", "gap")
        },
        "strata": {},
    }
    for measure in MEASURES:
        labels = quartile_labels([r[measure] for r in rows])
        buckets = defaultdict(list)
        for label, row in zip(labels, rows):
            buckets[label].append(row)
        report["strata"][measure] = {
            label: {
                "episodes": len(group),
                "mean_measure": sum(r[measure] for r in group) / len(group),
                "model_error": sum(r["model_error"] for r in group) / len(group),
                "identity_error": sum(r["identity_error"] for r in group) / len(group),
                "gap": sum(r["gap"] for r in group) / len(group),
                "relative_gain": (
                    sum(r["gap"] for r in group)
                    / max(sum(r["identity_error"] for r in group), 1e-6)
                ),
            }
            for label, group in sorted(buckets.items())
        }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    o = report["overall"]
    print(f"\noverall: model {o['model_error']:.1f} | identity "
          f"{o['identity_error']:.1f} | gap {o['gap']:.1f} deg")
    for measure, strata in report["strata"].items():
        print(f"\n=== stratified by {measure} (Q1 = gentlest) ===")
        print(f"{'':>4} {'n':>5} {'measure':>9} {'model':>8} {'identity':>9} "
              f"{'gap':>7} {'gain':>7}")
        for label, row in strata.items():
            print(f"{label:>4} {row['episodes']:>5} {row['mean_measure']:>9.3f} "
                  f"{row['model_error']:>8.1f} {row['identity_error']:>9.1f} "
                  f"{row['gap']:>7.1f} {row['relative_gain']:>7.1%}")
    print("\nread: compare GAP and GAIN across Q1..Q4, not raw error. A clearly")
    print("wider gap on gentle impacts supports the friction hypothesis; a flat")
    print("gap means impact violence is not what limits predictability.")


if __name__ == "__main__":
    main()
