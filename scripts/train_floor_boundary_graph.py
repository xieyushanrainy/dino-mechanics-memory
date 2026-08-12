#!/usr/bin/env python3
"""Matched explicit-floor-graph versus zero-boundary motion experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.floor_boundary_graph import BoundaryConditionedMotion
from dino_mechanics_memory.losses import com_trajectory_loss
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.rotation_kabsch import (
    PointwiseKabschRotation, kabsch_rotation_loss,
)
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all,
)


def load_kabsch(module, path, seed, device):
    state = torch.load(path, map_location=device, weights_only=False)
    if (
        state.get("stage") != "rotation_kabsch"
        or state.get("architecture_contract") != module.contract_version
        or state.get("seed") != seed
    ):
        raise ValueError("incompatible matching-seed weighted-Kabsch checkpoint")
    module.load_state_dict(state["model"], strict=True)


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "dataset", "manifest", "config", "global-checkpoint",
        "kabsch-checkpoint", "output",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--condition", required=True, choices=("control", "boundary"))
    parser.add_argument("--seed", type=int, required=True, choices=(42, 123))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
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
    train_loader, validation_loader = loaders(
        args.dataset, manifest, args.seed, ("rigid", "soft_body"), options,
    )
    physical, _ = build_shared_modules(config, device)
    global_state = load_v5_stage(
        physical, args.global_checkpoint, "shared_global", device,
    )
    if global_state.get("seed") != args.seed:
        raise ValueError("global checkpoint seed mismatch")
    freeze(physical)
    old_rotation = PointwiseKabschRotation(
        config.model.hidden_dim, config.model.hidden_dim,
    ).to(device)
    load_kabsch(old_rotation, args.kabsch_checkpoint, args.seed, device)
    freeze(old_rotation)
    motion = BoundaryConditionedMotion(
        config.model.hidden_dim, 32, config.model.hidden_dim,
        use_boundary=args.condition == "boundary",
    ).to(device)
    motion.initialize_rotation(old_rotation)

    def step(batch):
        targets, _ = targets_and_stages(batch)
        with torch.no_grad():
            base = physical(**model_inputs(batch))
            reference, _, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            observed_step = batch["x1"] - batch["x0"]
            ballistic_gap = (
                base.ballistic_com[:, :, None, 2]
                + reference[:, None, :, 2]
                - batch["floor_z"][:, None, None]
            )
            provisional_rotation, _, _ = old_rotation(
                base.physical_hidden, reference, observed_step,
                ballistic_gap, batch["input_mask"], radius,
            )
        com, rotation, _ = motion(
            base.com, base.physical_hidden, provisional_rotation,
            reference, observed_step, ballistic_gap,
            batch["input_mask"], radius, batch["floor_z"],
        )
        frame_valid = batch["target_mask"].any(2)
        com_loss = com_trajectory_loss(
            com, targets.com, radius, frame_valid,
        ).total
        rotation_loss = kabsch_rotation_loss(
            rotation, targets.rotation,
            targets.valid_rotation & frame_valid,
        ).total
        return com_loss + 2.0 * rotation_loss

    best = _fit(
        "floor_boundary_" + args.condition, motion,
        train_loader, validation_loader, device, step,
        Path(args.output), args.seed, config, options,
        protected=(("global", physical), ("initial_kabsch", old_rotation)),
        metadata={
            "condition": args.condition,
            "matched_ablation": True,
            "boundary": "analytic_floor_node_dynamic_point_plane_edges",
            "objective": "standard_com_trajectory_plus_2x_kabsch_rotation",
            "floor_specific_loss": False,
            "test_data_used": False,
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
