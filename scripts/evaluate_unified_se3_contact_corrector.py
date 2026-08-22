#!/usr/bin/env python3
"""Evaluate the frozen-global -> unified SE(3) rigid contact pipeline."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic, rotation_matrix_to_vector
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import point_plane_distance
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import build_shared_modules, load_v5_stage
from dino_mechanics_memory.unified_contact_corrector import (
    UnifiedSE3ContactCorrector, UnifiedSE3ContactCorrectorV2,
    UnifiedSE3ContactCorrectorV3,
)
from dino_mechanics_memory.validation_panels import classify_boundary_panel


def angular_velocity(rotation):
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    return rotation_matrix_to_vector(relative)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "global-checkpoint", "corrector-checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--architecture", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--checkpoint-stage", choices=("linear", "angular", "joint"), default="joint")
    args = parser.parse_args()
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    physical.eval()
    corrector_class = {
        "v1": UnifiedSE3ContactCorrector,
        "v2": UnifiedSE3ContactCorrectorV2,
        "v3": UnifiedSE3ContactCorrectorV3,
    }[args.architecture]
    corrector = corrector_class(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    expected_stage = {
        "v1": "unified_se3_contact_corrector",
        "v2": "unified_se3_contact_corrector_v2",
        "v3": f"unified_se3_contact_v3_{args.checkpoint_stage}",
    }[args.architecture]
    state = load_v5_stage(
        corrector, args.corrector_checkpoint,
        expected_stage, device,
    )
    corrector.eval()
    validation = dataset(
        args.dataset, manifest, "validation", families=("rigid",), seed=state["seed"],
    )
    groups = defaultdict(lambda: defaultdict(list))
    panels = defaultdict(lambda: defaultdict(list))

    with torch.inference_mode():
        for sample in validation:
            batch = {
                key: (value[None].to(device) if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            boundaries = {
                key: batch[key] for key in
                ("boundary_point", "boundary_normal", "boundary_velocity", "boundary_mask")
            }
            baseline = physical(**model_inputs(batch))
            shape, observed, radius = centered_reference(batch["x1"], batch["input_mask"])
            corrected = corrector(
                baseline.com, baseline.rotation, shape, baseline.physical_hidden,
                batch["input_mask"], radius, observed, **boundaries,
            )
            targets, _ = targets_and_stages(batch)
            target_distance = point_plane_distance(
                batch["target"], boundaries["boundary_point"], boundaries["boundary_normal"],
            )
            valid = batch["target_mask"][..., None] & boundaries["boundary_mask"][:, None, None]
            target_minimum = target_distance.masked_fill(~valid, torch.inf).amin((2, 3)) / radius[:, None]
            contact = target_minimum <= 0.02
            target_com = (batch["target"] * batch["target_mask"][..., None]).sum(2)
            target_com /= batch["target_mask"].sum(2, keepdim=True).clamp_min(1)
            target_speed = torch.linalg.vector_norm(target_com[:, 1:] - target_com[:, :-1], dim=-1) / radius[:, None]
            rest = contact[:, 1:] & (target_speed <= 0.01)
            panel = classify_boundary_panel(
                sample.get("environment", "floor"), batch["target"], batch["target_mask"],
                radius, boundaries["boundary_point"], boundaries["boundary_normal"],
                boundaries["boundary_mask"],
            )
            for name, rotation, position, com in (
                ("baseline", baseline.rotation, baseline.position, baseline.com),
                ("unified", corrected.rotation, corrected.position, corrected.com),
            ):
                point = torch.linalg.vector_norm(position - batch["target"], dim=-1) / radius[:, None, None]
                point = float((point * batch["target_mask"]).sum() / batch["target_mask"].sum().clamp_min(1))
                rotation_error = rotation_geodesic(rotation, targets.rotation) * 180 / torch.pi
                rotation_error = float(
                    (rotation_error * targets.valid_rotation).sum()
                    / targets.valid_rotation.sum().clamp_min(1)
                )
                predicted_distance = point_plane_distance(
                    position, boundaries["boundary_point"], boundaries["boundary_normal"],
                ).masked_fill(~valid, torch.inf).amin((2, 3)) / radius[:, None]
                false_float = float(((predicted_distance > 0.05) & contact).sum() / contact.sum().clamp_min(1))
                speed = torch.linalg.vector_norm(com[:, 1:] - com[:, :-1], dim=-1) / radius[:, None]
                rest_speed = float((speed * rest).sum() / rest.sum().clamp_min(1))
                moving = float(((speed > 0.01) & rest).sum() / rest.sum().clamp_min(1))
                predicted_omega = angular_velocity(rotation)
                target_omega = angular_velocity(targets.rotation)
                omega_valid = targets.valid_rotation[:, 1:] & targets.valid_rotation[:, :-1]
                omega_error = torch.linalg.vector_norm(predicted_omega - target_omega, dim=-1)
                omega_error = float((omega_error * omega_valid).sum() / omega_valid.sum().clamp_min(1))
                metrics = {
                    "point_error": point,
                    "rotation_degrees": rotation_error,
                    "angular_velocity_error": omega_error,
                    "false_floating_rate": false_float,
                    "rest_mean_com_speed": rest_speed,
                    "rest_moving_frame_rate": moving,
                }
                for metric, value in metrics.items():
                    groups[name][metric].append(value)
                    panels[panel][name + "_" + metric].append(value)

    mean = lambda values: {key: sum(items) / len(items) for key, items in values.items()}
    report = {
        "seed": state["seed"], "split": "validation", "test_data_used": False,
        "pipeline": f"frozen_global_then_unified_se3_contact_{args.architecture}",
        "metrics": {name: mean(values) for name, values in groups.items()},
        "panels": {name: mean(values) for name, values in panels.items()},
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
