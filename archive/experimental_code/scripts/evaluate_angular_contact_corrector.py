#!/usr/bin/env python3
"""Evaluate post-contact and late-rest rotation credibility on validation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import (
    GaussianAngularContactCorrector, GaussianContactRigidCorrector,
    point_plane_distance,
)
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import build_shared_modules, load_v5_stage
from dino_mechanics_memory.validation_panels import classify_boundary_panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--global-checkpoint", required=True)
    parser.add_argument("--linear-checkpoint", required=True)
    parser.add_argument("--angular-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    physical.eval()
    linear = GaussianContactRigidCorrector(config.model.hidden_dim).to(device)
    load_v5_stage(linear, args.linear_checkpoint, "contact_corrector", device)
    linear.eval()
    angular_state = torch.load(args.angular_checkpoint, map_location=device, weights_only=False)
    angular = GaussianAngularContactCorrector(config.model.hidden_dim).to(device)
    angular.load_state_dict(angular_state["model"])
    angular.eval()
    validation = dataset(
        args.dataset, manifest, "validation", families=("rigid", "soft_body"),
        seed=angular_state["seed"],
    )
    collected = defaultdict(lambda: defaultdict(list))
    panel_collected = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with torch.inference_mode():
        for sample in validation:
            batch = {
                key: (value[None].to(device) if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(batch["x1"], batch["input_mask"])
            boundaries = {key: batch[key] for key in (
                "boundary_point", "boundary_normal", "boundary_velocity", "boundary_mask",
            )}
            linear_output = linear(
                baseline.com, baseline.rotation, shape, baseline.physical_hidden,
                batch["input_mask"], radius, observed_com, **boundaries,
            )
            output = angular(
                linear_output.com, baseline.rotation, shape, baseline.physical_hidden,
                batch["input_mask"], radius, **boundaries,
            )
            targets, _ = targets_and_stages(batch)
            distance = point_plane_distance(
                batch["target"], boundaries["boundary_point"], boundaries["boundary_normal"],
            )
            valid_boundary = batch["target_mask"][..., None] & boundaries["boundary_mask"][:, None, None]
            minimum = distance.masked_fill(~valid_boundary, torch.inf).amin((2, 3))
            contact = minimum <= 0.02 * radius[:, None]
            occurred = contact.long().cumsum(1).gt(0)
            valid = targets.valid_rotation & batch["target_mask"].any(2)
            post = occurred & valid
            late = post & (
                torch.arange(post.shape[1], device=device)[None] >= post.shape[1] - 12
            )
            cohort = "rigid_only" if sample["family"] == "rigid" else "soft_inclusive"
            panel = classify_boundary_panel(
                sample.get("environment", "floor"), batch["target"],
                batch["target_mask"], radius, boundaries["boundary_point"],
                boundaries["boundary_normal"], boundaries["boundary_mask"],
            )
            for name, rotation, position in (
                ("baseline", baseline.rotation, baseline.position),
                ("linear", baseline.rotation, linear_output.position),
                ("angular", output.rotation, output.position),
            ):
                error = rotation_geodesic(rotation, targets.rotation) * 180 / torch.pi
                collected[cohort][f"{name}_post_rotation_degrees"].append(
                    float((error * post).sum() / post.sum().clamp_min(1))
                )
                panel_collected[panel][cohort][f"{name}_post_rotation_degrees"].append(
                    float((error * post).sum() / post.sum().clamp_min(1))
                )
                collected[cohort][f"{name}_late_rotation_degrees"].append(
                    float((error * late).sum() / late.sum().clamp_min(1))
                )
                panel_collected[panel][cohort][f"{name}_late_rotation_degrees"].append(
                    float((error * late).sum() / late.sum().clamp_min(1))
                )
                point_error = torch.linalg.vector_norm(position - batch["target"], dim=-1) / radius[:, None, None]
                collected[cohort][f"{name}_post_point_error"].append(
                    float((point_error * batch["target_mask"] * occurred[..., None]).sum()
                          / (batch["target_mask"] * occurred[..., None]).sum().clamp_min(1))
                )
                panel_collected[panel][cohort][f"{name}_post_point_error"].append(
                    float((point_error * batch["target_mask"] * occurred[..., None]).sum()
                          / (batch["target_mask"] * occurred[..., None]).sum().clamp_min(1))
                )
                predicted_distance = point_plane_distance(
                    position, boundaries["boundary_point"], boundaries["boundary_normal"],
                ).masked_fill(~valid_boundary, torch.inf).amin((2, 3)) / radius[:, None]
                false_floating = float(
                    ((predicted_distance > 0.05) & contact).sum()
                    / contact.sum().clamp_min(1)
                )
                collected[cohort][f"{name}_false_floating_rate"].append(false_floating)
                panel_collected[panel][cohort][f"{name}_false_floating_rate"].append(false_floating)
            projection_shift = torch.linalg.vector_norm(
                output.com - linear_output.com, dim=-1,
            ) / radius[:, None]
            projection_shift = float(
                (projection_shift * contact).sum() / contact.sum().clamp_min(1)
            )
            collected[cohort]["angular_mean_projection_shift"].append(projection_shift)
            panel_collected[panel][cohort]["angular_mean_projection_shift"].append(projection_shift)
    report = {
        "seed": angular_state["seed"], "split": "validation", "test_data_used": False,
        "cohorts": {
            cohort: {metric: sum(values) / len(values) for metric, values in metrics.items()}
            for cohort, metrics in collected.items()
        },
        "panels": {
            panel: {
                cohort: {metric: sum(values) / len(values) for metric, values in metrics.items()}
                for cohort, metrics in cohorts.items()
            }
            for panel, cohorts in panel_collected.items()
        },
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
