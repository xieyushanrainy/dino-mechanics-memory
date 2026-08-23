#!/usr/bin/env python3
"""Train the unified translation/rotation contact stage over frozen global motion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all,
)
from dino_mechanics_memory.unified_contact_corrector import (
    UnifiedSE3ContactCorrector, UnifiedSE3ContactCorrectorV2,
    unified_contact_loss,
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
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--architecture", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    options = TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws,
        learning_rate=args.lr, patience=args.patience, accumulation=4,
        lr_plateau_patience=5, lr_plateau_factor=0.5,
        min_learning_rate=1e-6,
    )
    train_loader, validation_loader = loaders(
        args.dataset, manifest, args.seed, ("rigid",), options,
    )
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical)
    corrector_class = UnifiedSE3ContactCorrectorV2 if args.architecture == "v2" else UnifiedSE3ContactCorrector
    corrector = corrector_class(
        physical_dim=config.model.hidden_dim,
        boundary_top_k=config.model.boundary_top_k,
    ).to(device)

    def step(batch):
        boundaries = (
            {key: batch[key] for key in BOUNDARY_KEYS}
            if all(key in batch for key in BOUNDARY_KEYS)
            else floor_as_boundary(batch["floor_z"])
        )
        targets, _ = targets_and_stages(batch)
        with torch.no_grad():
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
        output = corrector(
            baseline.com, baseline.rotation, shape, baseline.physical_hidden,
            batch["input_mask"], radius, observed_com, **boundaries,
        )
        loss = unified_contact_loss(
            output, batch["target"], batch["target_mask"],
            targets.rotation, targets.valid_rotation,
            baseline.com, baseline.rotation, radius, observed_com,
            boundaries["boundary_point"], boundaries["boundary_normal"],
            boundaries["boundary_mask"],
            tangential_rest_weight=5.0 if args.architecture == "v2" else 0.0,
            floor_tangential_rest_weight=2.5 if args.architecture == "v2" else 0.0,
        )
        return loss.total, loss.metrics()

    stage = "unified_se3_contact_corrector_v2" if args.architecture == "v2" else "unified_se3_contact_corrector"
    best = _fit(
        stage, corrector,
        train_loader, validation_loader, device, step,
        Path(args.output), args.seed, config, options,
        protected=(("shared_physical", physical),),
        metadata={
            "order": "frozen_global_then_unified_se3_contact",
            "replaces": ["contact_corrector", "angular_contact_corrector"],
            "selection_population": "rigid_only",
            "rest_policy": "persistent_com_rest_with_supervised_angular_velocity_v1",
            "support_policy": "dense_support_plus_top4_tail_floating_v1",
            "boundary_top_k": config.model.boundary_top_k,
            "architecture_version": args.architecture,
            "tangential_rest_weight": 5.0 if args.architecture == "v2" else 0.0,
            "floor_tangential_rest_selection_weight": 2.5 if args.architecture == "v2" else 0.0,
            "angular_learning_rate_multiplier": 2.0 if args.architecture == "v2" else 1.0,
            "test_data_used": False,
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
