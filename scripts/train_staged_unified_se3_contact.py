#!/usr/bin/env python3
"""Train one deployable unified corrector in linear, angular, and joint stages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import rotation_matrix_to_vector
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import (
    AngularContactOutput, ContactCorrectionOutput, angular_contact_loss,
    contact_corrector_loss, point_plane_distance,
)
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze, module_sha256
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all,
)
from dino_mechanics_memory.unified_contact_corrector import UnifiedSE3ContactCorrectorV3


def set_trainable(model, stage: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(stage == "joint")
    if stage == "linear":
        modules = (model.input, model.linear_recurrent, model.velocity_delta, model.linear_activation)
    elif stage == "angular":
        modules = (model.angular_recurrent, model.axis_angle, model.angular_activation)
    elif stage == "joint":
        return
    else:
        raise ValueError(stage)
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def as_linear(output, baseline_com):
    return ContactCorrectionOutput(
        output.com, output.position, output.contact_strength,
        output.minimum_distance, output.com - baseline_com,
    )


def as_angular(output):
    return AngularContactOutput(
        output.com, output.rotation, output.position, output.contact_strength,
        output.minimum_distance, output.angular_correction,
    )


def angular_velocity_terms(output, target_rotation, valid_rotation, target_position,
                           target_mask, radius, boundary_point, boundary_normal,
                           boundary_mask):
    predicted_relative = output.rotation[:, :-1].transpose(-1, -2) @ output.rotation[:, 1:]
    target_relative = target_rotation[:, :-1].transpose(-1, -2) @ target_rotation[:, 1:]
    predicted = rotation_matrix_to_vector(predicted_relative)
    target = rotation_matrix_to_vector(target_relative)
    distance = point_plane_distance(target_position, boundary_point, boundary_normal)
    valid_boundary = target_mask[..., None] & boundary_mask[:, None, None]
    contact = distance.masked_fill(~valid_boundary, torch.inf).amin((2, 3)) <= 0.02 * radius[:, None]
    occurred = contact.long().cumsum(1).gt(0)
    valid = valid_rotation[:, 1:] & valid_rotation[:, :-1] & occurred[:, 1:]
    error = F.smooth_l1_loss(predicted, target, reduction="none", beta=0.01).sum(-1)
    velocity = (error * valid).sum() / valid.sum().clamp_min(1)
    target_speed = torch.linalg.vector_norm(target, dim=-1)
    predicted_speed = torch.linalg.vector_norm(predicted, dim=-1)
    spinning = valid & (target_speed > 0.01)
    spin_error = torch.relu(target_speed - predicted_speed - 0.005).square()
    spin = (spin_error * spinning).sum() / spinning.sum().clamp_min(1)
    return velocity, spin


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "global-checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--initialize-from")
    parser.add_argument("--stage", choices=("linear", "angular", "joint"), required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(42, 123, 456))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--patience", type=int, required=True)
    args = parser.parse_args()
    seed_all(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    options = TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws, learning_rate=args.lr,
        patience=args.patience, accumulation=4, lr_plateau_patience=5,
        lr_plateau_factor=0.5, min_learning_rate=1e-6,
    )
    train_loader, validation_loader = loaders(
        args.dataset, manifest, args.seed, ("rigid",), options,
    )
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical)
    model = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    output_path = Path(args.output)
    if args.initialize_from and not (output_path / "latest.pt").exists():
        source = torch.load(args.initialize_from, map_location=device, weights_only=False)
        if source.get("architecture_contract") != model.contract_version:
            raise ValueError("initial checkpoint is not a staged unified v3 checkpoint")
        if int(source.get("seed", -1)) != args.seed:
            raise ValueError("initial checkpoint seed does not match")
        model.load_state_dict(source["model"], strict=True)
    elif args.stage != "linear" and not (output_path / "latest.pt").exists():
        raise ValueError("angular and joint stages require --initialize-from")
    set_trainable(model, args.stage)

    def step(batch):
        boundaries = (
            {key: batch[key] for key in BOUNDARY_KEYS}
            if all(key in batch for key in BOUNDARY_KEYS)
            else floor_as_boundary(batch["floor_z"])
        )
        targets, _ = targets_and_stages(batch)
        with torch.no_grad():
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(batch["x1"], batch["input_mask"])
        output = model(
            baseline.com, baseline.rotation, shape, baseline.physical_hidden,
            batch["input_mask"], radius, observed_com, **boundaries,
        )
        linear = contact_corrector_loss(
            as_linear(output, baseline.com), batch["target"], batch["target_mask"],
            baseline.com, radius, boundaries["boundary_point"],
            boundaries["boundary_normal"], boundaries["boundary_mask"],
            observed_com=observed_com, velocity_match_weight=1.0,
            rest_velocity_weight=5.0, tangential_rest_weight=5.0,
            terminal_drift_weight=2.0, robust_persistent_rest=True,
        )
        if args.stage == "linear":
            metrics = {f"linear_{key}": value for key, value in linear.__dict__.items() if key != "total"}
            return linear.total, metrics
        angular = angular_contact_loss(
            as_angular(output), targets.rotation, batch["target"],
            batch["target_mask"], targets.valid_rotation, baseline.rotation,
            radius, boundaries["boundary_point"], boundaries["boundary_normal"],
            boundaries["boundary_mask"], corrected_com=None,
        )
        omega, spin = angular_velocity_terms(
            output, targets.rotation, targets.valid_rotation,
            batch["target"], batch["target_mask"], radius,
            boundaries["boundary_point"], boundaries["boundary_normal"],
            boundaries["boundary_mask"],
        )
        angular_total = angular.total + omega + 0.5 * spin
        metrics = {f"angular_{key}": value for key, value in angular.__dict__.items() if key != "total"}
        metrics.update({"angular_velocity": omega, "spin_preservation": spin})
        if args.stage == "angular":
            return angular_total, metrics
        metrics.update({f"linear_{key}": value for key, value in linear.__dict__.items() if key != "total"})
        return linear.total + angular_total, metrics

    stage_name = f"unified_se3_contact_v3_{args.stage}"
    source_hash = None
    if args.initialize_from:
        source_state = torch.load(args.initialize_from, map_location="cpu", weights_only=False)
        source_hash = module_sha256(model) if not source_state else str(args.initialize_from)
    best = _fit(
        stage_name, model, train_loader, validation_loader, device, step,
        output_path, args.seed, config, options,
        protected=(("shared_physical", physical),),
        metadata={
            "pipeline": "staged_unified_se3_v3",
            "optimization_stage": args.stage,
            "initial_checkpoint": source_hash,
            "selection_population": "rigid_only",
            "linear_objective": "successful_final_linear_rest_v1",
            "angular_objective": "rotation_plus_angular_velocity_and_spin_v1",
            "test_data_used": False,
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
