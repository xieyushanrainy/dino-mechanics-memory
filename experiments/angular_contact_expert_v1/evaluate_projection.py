#!/usr/bin/env python3
"""Evaluate the stable-pose projection, reporting WITH and WITHOUT it.

The projection is a deterministic post-process, so it could flatter any metric
it touches. Every number is therefore reported both ways on the same episodes,
and the rotation error is reported alongside the stability metrics because
tipping a body onto a supportable pose CHANGES its orientation and may well make
the geodesic error worse. That trade has to be visible, not buried.

Validation by default. Pass --split test only for a deliberate final evaluation.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import canonical_targets, rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import point_plane_distance
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import build_shared_modules, load_v5_stage
from dino_mechanics_memory.unified_contact_corrector import UnifiedSE3ContactCorrectorV3
from dino_mechanics_memory.validation_panels import classify_boundary_panel

from .stability import resting_frames, support_margin
from .stable_pose_projection import project_to_stable_pose

DEG = 180.0 / torch.pi


def measure(position, com, rotation, targets, batch, radius, boundaries, resting):
    normal = F.normalize(boundaries["boundary_normal"], dim=-1, eps=1e-8)
    valid = targets.valid_rotation & batch["target_mask"].any(2)
    divisor = valid.sum().clamp_min(1)
    margin, has_contact = support_margin(
        position, com, batch["input_mask"], radius,
        boundaries["boundary_point"], normal, boundaries["boundary_mask"],
    )
    supported = resting & has_contact
    rest_divisor = supported.sum().clamp_min(1)
    distance = point_plane_distance(position, boundaries["boundary_point"], normal)
    plane_valid = (
        batch["target_mask"][..., None] & boundaries["boundary_mask"][:, None, None]
    )
    minimum = distance.masked_fill(~plane_valid, torch.inf).amin((2, 3)) / radius[:, None]
    target_distance = point_plane_distance(
        batch["target"], boundaries["boundary_point"], normal,
    ).masked_fill(~plane_valid, torch.inf).amin((2, 3)) / radius[:, None]
    target_contact = target_distance <= 0.02
    point_error = torch.linalg.vector_norm(
        position - batch["target"], dim=-1,
    ) / radius[:, None, None]
    return {
        "unstable_rest_fraction": float(
            ((margin > 1.0).to(margin.dtype) * supported).sum() / rest_divisor
        ),
        "support_margin": float((margin * supported).sum() / rest_divisor),
        "rotation_degrees": float(
            (rotation_geodesic(rotation, targets.rotation) * DEG * valid).sum() / divisor
        ),
        "point_error": float(
            (point_error * batch["target_mask"]).sum()
            / batch["target_mask"].sum().clamp_min(1)
        ),
        "penetration_fraction": float((-minimum).clamp_min(0).mean()),
        "false_floating_rate": float(
            ((minimum > 0.05) & target_contact).sum() / target_contact.sum().clamp_min(1)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "global-checkpoint",
                 "linear-checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", default="validation",
                        choices=("validation", "test"))
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical)
    physical.eval()
    expert = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    expert.load_state_dict(torch.load(
        args.linear_checkpoint, map_location=device, weights_only=False,
    )["model"], strict=True)
    expert.eval()
    freeze(expert)

    episodes = dataset(
        args.dataset, manifest, args.split, families=("rigid",), seed=42,
        **({"allow_sealed_test": True} if args.split == "test" else {}),
    )
    arms = defaultdict(lambda: defaultdict(list))
    panels = defaultdict(lambda: defaultdict(list))
    tips, applied_count, total = [], 0, 0

    with torch.inference_mode():
        for sample in episodes:
            batch = {
                key: (value[None].to(device) if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            boundaries = (
                {key: batch[key] for key in BOUNDARY_KEYS}
                if all(key in batch for key in BOUNDARY_KEYS)
                else floor_as_boundary(batch["floor_z"])
            )
            shape, observed_com, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            targets = canonical_targets(
                batch["x1"], batch["target"], batch["input_mask"], batch["target_mask"],
            )
            base = physical(**model_inputs(batch))
            out = expert(
                base.com, base.rotation, shape, base.physical_hidden,
                batch["input_mask"], radius, observed_com, **boundaries,
            )
            resting = resting_frames(
                batch["target"], batch["target_mask"], radius,
                boundaries["boundary_point"], boundaries["boundary_normal"],
                boundaries["boundary_mask"],
            )
            projected = project_to_stable_pose(
                out.position, out.com, out.rotation, shape, radius,
                batch["input_mask"], boundaries["boundary_point"],
                boundaries["boundary_normal"], boundaries["boundary_mask"],
            )
            total += 1
            applied_count += int(projected.applied.sum())
            if bool(projected.applied.any()):
                tips.append(float(projected.tip_degrees[projected.applied].mean()))

            panel = classify_boundary_panel(
                sample.get("environment", "floor"), batch["target"],
                batch["target_mask"], radius, boundaries["boundary_point"],
                boundaries["boundary_normal"], boundaries["boundary_mask"],
            )
            for name, (p, c, r) in {
                "without": (out.position, out.com, out.rotation),
                "with": (projected.position, projected.com, projected.rotation),
            }.items():
                values = measure(
                    p, c, r, targets, batch, radius, boundaries, resting,
                )
                for metric, value in values.items():
                    if value == value:
                        arms[name][metric].append(value)
                        panels[f"{name}:{panel}"][metric].append(value)

    def mean(values):
        return {k: sum(v) / len(v) for k, v in values.items() if v}

    report = {
        "probe": "stable_pose_projection",
        "split": args.split,
        "families": ["rigid"],
        "sealed_test_used": args.split == "test",
        "episodes": total,
        "episodes_corrected": applied_count,
        "mean_tip_degrees": (sum(tips) / len(tips)) if tips else 0.0,
        "arms": {k: mean(v) for k, v in arms.items()},
        "panels": {k: mean(v) for k, v in panels.items()},
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n{args.split}: {total} rigid episodes, "
          f"{applied_count} corrected ({applied_count / max(total, 1):.0%}), "
          f"mean tip {report['mean_tip_degrees']:.1f} deg\n")
    keys = ["unstable_rest_fraction", "support_margin", "rotation_degrees",
            "point_error", "false_floating_rate", "penetration_fraction"]
    print(f"{'metric':>24} {'without':>10} {'with':>10} {'change':>10}")
    print("-" * 58)
    for key in keys:
        a = report["arms"]["without"].get(key, float("nan"))
        b = report["arms"]["with"].get(key, float("nan"))
        print(f"{key:>24} {a:>10.4f} {b:>10.4f} {b - a:>+10.4f}")
    print("\nrotation_degrees and point_error are the honest cost: tipping a body")
    print("onto a supportable pose changes its orientation. If stability improves")
    print("and those worsen, that is a trade to state, not a win to claim.")


if __name__ == "__main__":
    main()
