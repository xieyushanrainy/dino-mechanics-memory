#!/usr/bin/env python3
"""Train the isolated rigid-prior two-pass physical trunk from scratch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.training import (
    TrainOptions,
    _fit,
    loaders,
    seed_all,
)

from .losses import two_pass_physical_loss
from .model import RigidPriorTwoPassPhysicalModel


STAGE = "rotation_rigid_prior_twopass_global_v1"


def build_model(config: V5Config, device: torch.device | str):
    values = config.model
    return RigidPriorTwoPassPhysicalModel(
        hidden_dim=values.hidden_dim,
        frames=values.frames,
        dropout=values.dropout,
        blocks=values.blocks,
        heads=values.heads,
        boundary_message_dim=values.boundary_message_dim,
        boundary_top_k=values.boundary_top_k,
    ).to(device)


def load_experiment_checkpoint(model, path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("stage") != STAGE:
        raise ValueError(f"expected stage {STAGE}")
    if state.get("architecture_contract") != model.contract_version:
        raise ValueError("two-pass experiment architecture mismatch")
    model.load_state_dict(state["model"], strict=True)
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(42, 123, 456))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--accumulation", type=int, default=4)
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    options = TrainOptions(
        epochs=args.epochs,
        draws_per_epoch=args.draws,
        learning_rate=args.lr,
        patience=args.patience,
        accumulation=args.accumulation,
        lr_plateau_patience=5,
        lr_plateau_factor=0.5,
        min_learning_rate=1e-6,
        global_com_weight=1.0,
        global_rotation_weight=2.0,
    )
    train_loader, validation_loader = loaders(
        args.dataset, manifest, args.seed, ("rigid", "soft_body"), options,
    )
    model = build_model(config, device)

    def step(batch):
        targets, stages = targets_and_stages(batch)
        output = model(**model_inputs(batch))
        result = two_pass_physical_loss(
            output,
            batch,
            targets,
            rotation_frame_weights=stages.weights[:, 1:],
            com_weight=options.global_com_weight,
            rotation_weight=options.global_rotation_weight,
        )
        metrics = {
            name: value for name, value in result.__dict__.items()
            if name != "total"
        }
        return result.total, metrics

    best = _fit(
        STAGE,
        model,
        train_loader,
        validation_loader,
        device,
        step,
        Path(args.output),
        args.seed,
        config,
        options,
        metadata={
            "experiment": "rotation_rigid_prior_twopass_v1",
            "initialization": "random",
            "a1_repair": "rigid_observed_rotation_future_tokens",
            "a2_repair": "supervised_provisional_pose_then_boundary_then_final_pose",
            "selection_population": "balanced_rigid_and_soft_validation",
            "sealed_test_used": False,
            "promotion_status": "experimental_only",
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
