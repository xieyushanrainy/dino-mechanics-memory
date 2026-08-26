#!/usr/bin/env python3
"""Validation-only evaluator for the isolated two-pass physical trunk."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import (
    rotation_geodesic,
    rotation_matrix_to_vector,
)
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import point_plane_distance
from dino_mechanics_memory.data import (
    dataset,
    load_manifest,
    model_inputs,
    targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.validation_panels import classify_boundary_panel

from .train import build_model, load_experiment_checkpoint


def _angular_velocity(rotation):
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    return rotation_matrix_to_vector(relative)


def _mean(values):
    return {key: sum(items) / len(items) for key, items in values.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    model = build_model(config, device)
    state = load_experiment_checkpoint(model, args.checkpoint, device)
    model.eval()
    validation = dataset(
        args.dataset, manifest, "validation", seed=state["seed"],
    )
    cohorts = defaultdict(lambda: defaultdict(list))
    panels = defaultdict(lambda: defaultdict(list))

    with torch.inference_mode():
        for sample in validation:
            batch = {
                key: (value[None].to(device) if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            output = model(**model_inputs(batch))
            targets, _ = targets_and_stages(batch)
            shape, _, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            valid_rotation = targets.valid_rotation
            identity = torch.eye(
                3, device=device, dtype=output.rotation.dtype,
            ).expand_as(output.rotation)

            rotation_error = rotation_geodesic(
                output.rotation, targets.rotation,
            ) * 180 / torch.pi
            provisional_error = rotation_geodesic(
                output.provisional_rotation, targets.rotation,
            ) * 180 / torch.pi
            predicted_magnitude = rotation_geodesic(
                identity, output.rotation,
            ) * 180 / torch.pi
            target_magnitude = rotation_geodesic(
                identity, targets.rotation,
            ) * 180 / torch.pi
            divisor = valid_rotation.sum().clamp_min(1)
            predicted_magnitude_mean = float(
                (predicted_magnitude * valid_rotation).sum() / divisor
            )
            target_magnitude_mean = float(
                (target_magnitude * valid_rotation).sum() / divisor
            )
            predicted_omega = _angular_velocity(output.rotation)
            target_omega = _angular_velocity(targets.rotation)
            omega_valid = valid_rotation[:, 1:] & valid_rotation[:, :-1]
            omega_error = torch.linalg.vector_norm(
                predicted_omega - target_omega, dim=-1,
            )

            boundaries = {
                key: batch[key] for key in (
                    "boundary_point", "boundary_normal",
                    "boundary_velocity", "boundary_mask",
                )
            }
            distance = point_plane_distance(
                output.position,
                boundaries["boundary_point"], boundaries["boundary_normal"],
            )
            plane_valid = (
                batch["target_mask"][..., None]
                & boundaries["boundary_mask"][:, None, None]
            )
            minimum_distance = distance.masked_fill(
                ~plane_valid, torch.inf,
            ).amin((2, 3)) / radius[:, None]
            target_distance = point_plane_distance(
                batch["target"],
                boundaries["boundary_point"], boundaries["boundary_normal"],
            ).masked_fill(~plane_valid, torch.inf).amin((2, 3)) / radius[:, None]
            target_contact = target_distance <= 0.02
            false_floating = (
                (minimum_distance > 0.05) & target_contact
            ).sum() / target_contact.sum().clamp_min(1)
            penetration = (-minimum_distance).clamp_min(0).mean()

            target_com = (
                batch["target"] * batch["target_mask"][..., None]
            ).sum(2) / batch["target_mask"].sum(2, keepdim=True).clamp_min(1)
            target_speed = torch.linalg.vector_norm(
                target_com[:, 1:] - target_com[:, :-1], dim=-1,
            ) / radius[:, None]
            rest = target_contact[:, 1:] & (target_speed <= 0.01)
            rest_angular_speed = torch.linalg.vector_norm(
                predicted_omega, dim=-1,
            )

            prior_center = output.rigid_prior_position.mean(2, keepdim=True)
            prior_radius = torch.linalg.vector_norm(
                output.rigid_prior_position - prior_center, dim=-1,
            ).masked_fill(~batch["input_mask"][:, None], 0).amax(2)
            reference_radius = torch.linalg.vector_norm(
                shape, dim=-1,
            ).masked_fill(~batch["input_mask"], 0).amax(1)
            prior_radius_error = (
                prior_radius / reference_radius[:, None].clamp_min(1e-6) - 1
            ).abs().amax()

            late = valid_rotation[:, -10:]
            point_error = torch.linalg.vector_norm(
                output.position - batch["target"], dim=-1,
            ) / radius[:, None, None]
            metrics = {
                "rotation_degrees": float(
                    (rotation_error * valid_rotation).sum() / divisor
                ),
                "provisional_rotation_degrees": float(
                    (provisional_error * valid_rotation).sum() / divisor
                ),
                "late_rotation_degrees": float(
                    (rotation_error[:, -10:] * late).sum()
                    / late.sum().clamp_min(1)
                ),
                "predicted_rotation_magnitude_degrees": predicted_magnitude_mean,
                "target_rotation_magnitude_degrees": target_magnitude_mean,
                "rotation_magnitude_ratio": (
                    predicted_magnitude_mean / max(target_magnitude_mean, 1e-6)
                ),
                "angular_velocity_error": float(
                    (omega_error * omega_valid).sum()
                    / omega_valid.sum().clamp_min(1)
                ),
                "rest_angular_speed": float(
                    (rest_angular_speed * rest).sum() / rest.sum().clamp_min(1)
                ),
                "point_error": float(
                    (point_error * batch["target_mask"]).sum()
                    / batch["target_mask"].sum().clamp_min(1)
                ),
                "false_floating_rate": float(false_floating),
                "penetration_fraction": float(penetration),
                "rigid_prior_radius_error": float(prior_radius_error),
            }
            family = sample["family"]
            panel = classify_boundary_panel(
                sample.get("environment", "floor"),
                batch["target"], batch["target_mask"], radius,
                boundaries["boundary_point"], boundaries["boundary_normal"],
                boundaries["boundary_mask"],
            )
            for metric, value in metrics.items():
                cohorts[family][metric].append(value)
                panels[f"{family}:{panel}"][metric].append(value)

    report = {
        "stage": state["stage"],
        "architecture_contract": model.contract_version,
        "seed": state["seed"],
        "split": "validation",
        "sealed_test_used": False,
        "cohorts": {name: _mean(values) for name, values in cohorts.items()},
        "panels": {name: _mean(values) for name, values in panels.items()},
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
