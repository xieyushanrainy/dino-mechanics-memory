#!/usr/bin/env python3
"""Compare frozen baseline and contact-corrected credibility on validation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import (
    GaussianContactRigidCorrector, point_plane_distance,
)
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import build_shared_modules, load_v5_stage
from dino_mechanics_memory.validation_panels import classify_boundary_panel


def rates(position, target, target_mask, radius, boundaries):
    distance = point_plane_distance(
        position, boundaries["boundary_point"], boundaries["boundary_normal"],
    )
    target_distance = point_plane_distance(
        target, boundaries["boundary_point"], boundaries["boundary_normal"],
    )
    valid = target_mask[..., None] & boundaries["boundary_mask"][:, None, None]
    predicted_min = distance.masked_fill(~valid, torch.inf).amin((2, 3)) / radius[:, None]
    target_min = target_distance.masked_fill(~valid, torch.inf).amin((2, 3)) / radius[:, None]
    target_contact = target_min <= 0.02
    persistent = target_contact & torch.cat(
        (torch.zeros_like(target_contact[:, :1]), target_contact[:, :-1]), 1,
    )
    weights = target_mask[..., None]
    predicted_com = (position * weights).sum(2) / weights.sum(2).clamp_min(1)
    target_com = (target * weights).sum(2) / weights.sum(2).clamp_min(1)
    predicted_speed = torch.linalg.vector_norm(
        predicted_com[:, 1:] - predicted_com[:, :-1], dim=-1,
    ) / radius[:, None]
    target_speed = torch.linalg.vector_norm(
        target_com[:, 1:] - target_com[:, :-1], dim=-1,
    ) / radius[:, None]
    rest = target_contact[:, 1:] & (target_speed <= 0.01)
    return {
        "penetrating_frame_rate": (predicted_min < -0.005).float().mean().item(),
        "mean_penetration_depth": torch.relu(-predicted_min).mean().item(),
        "false_floating_rate": (
            ((predicted_min > 0.05) & target_contact).sum()
            / target_contact.sum().clamp_min(1)
        ).item(),
        "false_rebound_rate": (
            ((predicted_min > 0.05) & persistent).sum()
            / persistent.sum().clamp_min(1)
        ).item(),
        "rest_mean_com_speed": (
            (predicted_speed * rest).sum() / rest.sum().clamp_min(1)
        ).item(),
        "rest_moving_frame_rate": (
            ((predicted_speed > 0.01) & rest).sum() / rest.sum().clamp_min(1)
        ).item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--global-checkpoint", required=True)
    parser.add_argument("--corrector-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    physical.eval()
    checkpoint = torch.load(args.corrector_checkpoint, map_location=device, weights_only=False)
    corrector = GaussianContactRigidCorrector(config.model.hidden_dim).to(device)
    corrector.load_state_dict(checkpoint["model"])
    corrector.eval()
    validation = dataset(
        args.dataset, manifest, "validation",
        families=("rigid", "soft_body"), seed=checkpoint["seed"],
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
            boundaries = (
                {key: batch[key] for key in BOUNDARY_KEYS}
                if all(key in batch for key in BOUNDARY_KEYS)
                else floor_as_boundary(batch["floor_z"])
            )
            corrected = corrector(
                baseline.com, baseline.rotation, shape, baseline.physical_hidden,
                batch["input_mask"], radius, observed_com, **boundaries,
            )
            cohort = "rigid_only" if sample["family"] == "rigid" else "soft_inclusive"
            panel = classify_boundary_panel(
                sample.get("environment", "floor"), batch["target"],
                batch["target_mask"], radius, boundaries["boundary_point"],
                boundaries["boundary_normal"], boundaries["boundary_mask"],
            )
            for name, position in (("baseline", baseline.position), ("corrected", corrected.position)):
                values = rates(
                    position, batch["target"], batch["target_mask"], radius, boundaries,
                )
                for metric, value in values.items():
                    collected[cohort][f"{name}_{metric}"].append(value)
                    panel_collected[panel][cohort][f"{name}_{metric}"].append(value)
    report = {
        "seed": checkpoint["seed"], "split": "validation", "test_data_used": False,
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
    output = Path(args.output)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
