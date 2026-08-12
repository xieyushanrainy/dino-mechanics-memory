#!/usr/bin/env python3
"""Fast frozen-COM weighted-Kabsch rotation experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.rotation_kabsch import PointwiseKabschRotation, kabsch_rotation_loss
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--global-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(42, 123, 456))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(__import__("json").loads(Path(args.config).read_text()))
    options = TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws,
        learning_rate=args.lr, patience=args.patience, accumulation=4,
        lr_plateau_patience=3, lr_plateau_factor=0.5,
    )
    train_loader, validation_loader = loaders(
        args.dataset, manifest, args.seed, ("rigid", "soft_body"), options,
    )
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical)
    adapter = PointwiseKabschRotation(
        physical_dim=config.model.hidden_dim, hidden_dim=config.model.hidden_dim,
    ).to(device)

    def step(batch):
        targets, _ = targets_and_stages(batch)
        with torch.no_grad():
            global_output = physical(**model_inputs(batch))
            reference_shape, _, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            observed_step = batch["x1"] - batch["x0"]
            floor_gap = global_output.ballistic_com[:, :, None, 2] + reference_shape[:, None, :, 2] - batch["floor_z"][:, None, None]
        rotation, _, _ = adapter(
            global_output.physical_hidden, reference_shape, observed_step,
            floor_gap, batch["input_mask"], radius,
        )
        valid = targets.valid_rotation & batch["target_mask"].any(2)
        return kabsch_rotation_loss(rotation, targets.rotation, valid).total

    best = _fit(
        "rotation_kabsch", adapter, train_loader, validation_loader, device,
        step, Path(args.output), args.seed, config, options,
        protected=(("shared_physical", physical),),
        metadata={
            "com_policy": "frozen_matching_seed_global_checkpoint",
            "rotation_policy": "pointwise_motion_confidence_weighted_kabsch",
            "rotation_loss": "pi_normalized_so3_geodesic_plus_0.25_key_horizons",
            "test_data_used": False,
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
