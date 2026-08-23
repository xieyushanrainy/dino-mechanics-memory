#!/usr/bin/env python3
"""Train the frozen-global Gaussian contact rigid-state corrector MVP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import (
    GaussianContactRigidCorrector, contact_corrector_loss,
)
from dino_mechanics_memory.data import load_manifest, model_inputs
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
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
        epochs=args.epochs, draws_per_epoch=args.draws,
        learning_rate=args.lr, patience=args.patience, accumulation=4,
        lr_plateau_patience=3, lr_plateau_factor=0.5,
    )
    # The MVP decision target is rigid-body contact credibility. Keeping its
    # checkpoint selection rigid-only prevents the 2:1 soft cohort from
    # dominating this diagnostic experiment.
    train_loader, validation_loader = loaders(
        args.dataset, manifest, args.seed, ("rigid",), options,
    )
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical)
    corrector = GaussianContactRigidCorrector(config.model.hidden_dim).to(device)
    if args.initialize_from is not None:
        load_v5_stage(corrector, args.initialize_from, "contact_corrector", device)

    def step(batch):
        with torch.no_grad():
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            boundaries = (
                {key: batch[key] for key in BOUNDARY_KEYS}
                if all(key in batch for key in BOUNDARY_KEYS)
                else floor_as_boundary(batch["floor_z"])
            )
        output = corrector(
            baseline.com, baseline.rotation, shape, baseline.physical_hidden,
            batch["input_mask"], radius, observed_com, **boundaries,
        )
        return contact_corrector_loss(
            output, batch["target"], batch["target_mask"], baseline.com,
            radius, boundaries["boundary_point"], boundaries["boundary_normal"],
            boundaries["boundary_mask"], observed_com=observed_com,
        ).total

    best = _fit(
        "contact_corrector", corrector, train_loader, validation_loader,
        device, step, Path(args.output), args.seed, config, options,
        protected=(("shared_physical", physical),),
        metadata={
            "baseline_policy": "frozen_matching_seed_generic_boundary_kabsch",
            "contact_policy": "asymmetric_gaussian_near_plane",
            "state_policy": "recurrent_com_velocity_with_frozen_kabsch_rotation",
            "constraint_policy": "deterministic_multiplane_nonpenetration_projection",
            "selection_loss": "post_contact_plus_credibility_and_precontact_preservation",
            "selection_population": "rigid_only",
            "rest_policy": "solver_contact_velocity_match_and_rest_decay_v1",
            "initialized_from": str(args.initialize_from) if args.initialize_from else None,
            "test_data_used": False,
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
