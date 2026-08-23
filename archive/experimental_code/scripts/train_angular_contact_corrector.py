#!/usr/bin/env python3
"""Train angular contact/rest correction over frozen global and linear adapters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import (
    GaussianAngularContactCorrector, GaussianContactRigidCorrector,
    angular_contact_loss,
)
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--global-checkpoint", required=True)
    parser.add_argument("--linear-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(42, 123, 456))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--initialize-from", type=Path)
    args = parser.parse_args()
    seed_all(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    options = TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws, learning_rate=args.lr,
        patience=args.patience, accumulation=4, lr_plateau_patience=3,
        lr_plateau_factor=0.5,
    )
    train_loader, validation_loader = loaders(
        args.dataset, manifest, args.seed, ("rigid",), options,
    )
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical)
    linear = GaussianContactRigidCorrector(config.model.hidden_dim).to(device)
    load_v5_stage(linear, args.linear_checkpoint, "contact_corrector", device)
    freeze(linear)
    angular = GaussianAngularContactCorrector(config.model.hidden_dim).to(device)
    if args.initialize_from is not None:
        load_v5_stage(
            angular, args.initialize_from, "angular_contact_corrector", device,
        )

    def step(batch):
        targets, _ = targets_and_stages(batch)
        boundaries = (
            {key: batch[key] for key in BOUNDARY_KEYS}
            if all(key in batch for key in BOUNDARY_KEYS)
            else floor_as_boundary(batch["floor_z"])
        )
        with torch.no_grad():
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(batch["x1"], batch["input_mask"])
            corrected = linear(
                baseline.com, baseline.rotation, shape, baseline.physical_hidden,
                batch["input_mask"], radius, observed_com, **boundaries,
            )
        output = angular(
            corrected.com, baseline.rotation, shape, baseline.physical_hidden,
            batch["input_mask"], radius, **boundaries,
        )
        return angular_contact_loss(
            output, targets.rotation, batch["target"], batch["target_mask"],
            targets.valid_rotation, baseline.rotation, radius,
            boundaries["boundary_point"], boundaries["boundary_normal"],
            boundaries["boundary_mask"], corrected_com=corrected.com,
        ).total

    best = _fit(
        "angular_contact_corrector", angular, train_loader, validation_loader,
        device, step, Path(args.output), args.seed, config, options,
        protected=(("shared_physical", physical), ("linear_corrector", linear)),
        metadata={
            "global_policy": "frozen_generic_boundary_kabsch",
            "linear_policy": "frozen_gaussian_contact_corrector_v1",
            "rotation_policy": "contact_gated_so3_residual_with_rigid_reconstruction",
            "selection_population": "rigid_only",
            "support_policy": "target_contact_gap_and_projection_shift_v1",
            "initialized_from": str(args.initialize_from) if args.initialize_from else None,
            "test_data_used": False,
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
