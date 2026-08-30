#!/usr/bin/env python3
"""Evaluate the angular expert against the deployed linear-only baseline.

Reports the quantities the promotion gates are written on, per boundary panel:
rotation error, late rotation, angular-velocity error, false floating,
penetration, rest angular speed, and the support-margin statistics that make the
"balances at an implausible angle" symptom measurable for the first time.

Both arms are scored through the SAME rotation-preserving router, so the only
difference is whether the angular modules were trained. Validation only.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import (
    canonical_targets, rotation_geodesic, rotation_matrix_to_vector,
)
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

DEG = 180.0 / torch.pi


def build_expert(config, checkpoint, device):
    model = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    freeze(model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "global-checkpoint",
                 "linear-checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--angular-checkpoint", default=None,
                        help="omit to evaluate the linear-only baseline alone")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical)
    physical.eval()

    experts = {"linear_only": build_expert(config, args.linear_checkpoint, device)}
    if args.angular_checkpoint:
        experts["angular"] = build_expert(config, args.angular_checkpoint, device)

    validation = dataset(args.dataset, manifest, "validation",
                         families=("rigid",), seed=42)
    cohorts = defaultdict(lambda: defaultdict(list))
    panels = defaultdict(lambda: defaultdict(list))

    with torch.inference_mode():
        for sample in validation:
            batch = {
                key: (value[None].to(device) if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            boundaries = (
                {key: batch[key] for key in BOUNDARY_KEYS}
                if all(key in batch for key in BOUNDARY_KEYS)
                else floor_as_boundary(batch["floor_z"])
            )
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            targets = canonical_targets(
                batch["x1"], batch["target"],
                batch["input_mask"], batch["target_mask"],
            )
            resting = resting_frames(
                batch["target"], batch["target_mask"], radius,
                boundaries["boundary_point"], boundaries["boundary_normal"],
                boundaries["boundary_mask"],
            )
            panel = classify_boundary_panel(
                sample.get("environment", "floor"),
                batch["target"], batch["target_mask"], radius,
                boundaries["boundary_point"], boundaries["boundary_normal"],
                boundaries["boundary_mask"],
            )
            valid = targets.valid_rotation & batch["target_mask"].any(2)
            divisor = valid.sum().clamp_min(1)
            late = valid[:, -12:]

            target_distance = point_plane_distance(
                batch["target"], boundaries["boundary_point"],
                boundaries["boundary_normal"],
            )
            plane_valid = (
                batch["target_mask"][..., None]
                & boundaries["boundary_mask"][:, None, None]
            )
            target_contact = (
                target_distance.masked_fill(~plane_valid, torch.inf).amin((2, 3))
                / radius[:, None]
            ) <= 0.02

            for name, expert in experts.items():
                output = expert(
                    baseline.com, baseline.rotation, shape,
                    baseline.physical_hidden, batch["input_mask"], radius,
                    observed_com, **boundaries,
                )
                error = rotation_geodesic(output.rotation, targets.rotation) * DEG
                relative = (
                    output.rotation[:, :-1].transpose(-1, -2) @ output.rotation[:, 1:]
                )
                omega = rotation_matrix_to_vector(relative)
                target_relative = (
                    targets.rotation[:, :-1].transpose(-1, -2) @ targets.rotation[:, 1:]
                )
                target_omega = rotation_matrix_to_vector(target_relative)
                pair = valid[:, 1:] & valid[:, :-1]
                margin, has_contact = support_margin(
                    output.position, output.com, batch["input_mask"], radius,
                    boundaries["boundary_point"], boundaries["boundary_normal"],
                    boundaries["boundary_mask"],
                )
                supported = resting & has_contact
                rest_divisor = supported.sum().clamp_min(1)
                distance = point_plane_distance(
                    output.position, boundaries["boundary_point"],
                    boundaries["boundary_normal"],
                )
                minimum = distance.masked_fill(~plane_valid, torch.inf).amin((2, 3))
                minimum = minimum / radius[:, None]
                rest_speed = torch.linalg.vector_norm(omega, dim=-1) * DEG

                metrics = {
                    "rotation_degrees": float((error * valid).sum() / divisor),
                    "late_rotation_degrees": float(
                        (error[:, -12:] * late).sum() / late.sum().clamp_min(1)
                    ),
                    "angular_velocity_error": float(
                        (torch.linalg.vector_norm(omega - target_omega, dim=-1) * pair
                         ).sum() / pair.sum().clamp_min(1)
                    ),
                    "false_floating_rate": float(
                        ((minimum > 0.05) & target_contact).sum()
                        / target_contact.sum().clamp_min(1)
                    ),
                    "penetration_fraction": float((-minimum).clamp_min(0).mean()),
                    "support_margin": float(
                        (margin * supported).sum() / rest_divisor
                    ),
                    "unstable_rest_fraction": float(
                        ((margin > 1.0).to(margin.dtype) * supported).sum() / rest_divisor
                    ),
                    "floating_rest_fraction": float(
                        ((~has_contact) & resting).sum() / resting.sum().clamp_min(1)
                    ),
                    "rest_angular_speed": float(
                        (rest_speed * resting[:, 1:]).sum()
                        / resting[:, 1:].sum().clamp_min(1)
                    ),
                }
                for metric, value in metrics.items():
                    if value == value:  # drop NaN from empty masks
                        cohorts[name][metric].append(value)
                        panels[f"{name}:{panel}"][metric].append(value)

    def mean(values):
        return {k: sum(v) / len(v) for k, v in values.items() if v}

    report = {
        "probe": "angular_contact_expert_v1_evaluation",
        "split": "validation",
        "families": ["rigid"],
        "sealed_test_used": False,
        "arms": {name: mean(values) for name, values in cohorts.items()},
        "panels": {name: mean(values) for name, values in panels.items()},
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    keys = ["rotation_degrees", "late_rotation_degrees", "angular_velocity_error",
            "false_floating_rate", "penetration_fraction", "support_margin",
            "unstable_rest_fraction", "rest_angular_speed"]
    print(f"{'metric':>26}" + "".join(f"{n:>16}" for n in report["arms"]))
    print("-" * (26 + 16 * len(report["arms"])))
    for key in keys:
        cells = "".join(
            f"{report['arms'][n].get(key, float('nan')):>16.4f}"
            for n in report["arms"]
        )
        print(f"{key:>26}{cells}")
    if len(report["arms"]) == 2:
        a, b = report["arms"]["linear_only"], report["arms"]["angular"]
        print(f"\n{'panel':>28} {'rot linear':>11} {'rot angular':>12} "
              f"{'float lin':>10} {'float ang':>10}")
        for panel in sorted({p.split(":", 1)[1] for p in report["panels"]}):
            lin = report["panels"].get(f"linear_only:{panel}", {})
            ang = report["panels"].get(f"angular:{panel}", {})
            print(f"{panel:>28} {lin.get('rotation_degrees', float('nan')):>11.2f} "
                  f"{ang.get('rotation_degrees', float('nan')):>12.2f} "
                  f"{lin.get('false_floating_rate', float('nan')):>10.3f} "
                  f"{ang.get('false_floating_rate', float('nan')):>10.3f}")


if __name__ == "__main__":
    main()
