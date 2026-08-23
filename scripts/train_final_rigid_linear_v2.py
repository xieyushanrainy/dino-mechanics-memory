#!/usr/bin/env python3
"""Train/resume the final V3 linear-only rigid contact expert."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import (
    ContactCorrectionOutput, contact_corrector_loss,
)
from dino_mechanics_memory.data import load_manifest, model_inputs
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all,
)
from dino_mechanics_memory.unified_contact_corrector import UnifiedSE3ContactCorrectorV3


def set_trainable(model) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in (model.input, model.linear_recurrent, model.velocity_delta, model.linear_activation):
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def as_linear(output, baseline_com):
    return ContactCorrectionOutput(
        output.com, output.position, output.contact_strength,
        output.minimum_distance, output.com - baseline_com,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "global-checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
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
    set_trainable(model)

    def step(batch):
        boundaries = (
            {key: batch[key] for key in BOUNDARY_KEYS}
            if all(key in batch for key in BOUNDARY_KEYS)
            else floor_as_boundary(batch["floor_z"])
        )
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
        metrics = {f"linear_{key}": value for key, value in linear.__dict__.items() if key != "total"}
        return linear.total, metrics

    best = _fit(
        "unified_se3_contact_v3_linear", model, train_loader, validation_loader, device, step,
        output_path, args.seed, config, options,
        protected=(("shared_physical", physical),),
        metadata={
            "pipeline": "final_material_routed_rigid_path_v2",
            "optimization_stage": "linear_only",
            "selection_population": "rigid_only",
            "linear_objective": "successful_final_linear_rest_v1",
            "angular_expert": None,
            "test_data_used": False,
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
