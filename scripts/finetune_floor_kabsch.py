#!/usr/bin/env python3
"""Floor-aware COM + weighted-Kabsch fine-tuning experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.floor_losses import floor_consistency_loss
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.physical_losses import compute_v42_global_losses
from dino_mechanics_memory.rotation_kabsch import (
    PointwiseKabschRotation, kabsch_rotation_loss,
)
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all,
)


class FloorAwareGlobalMotion(nn.Module):
    """Fine-tuning bundle; frozen trunk, trainable COM head and Kabsch adapter."""

    contract_version = "floor_aware_com_kabsch_v1"

    def __init__(self, physical: nn.Module, rotation: nn.Module):
        super().__init__()
        self.physical = physical
        self.rotation = rotation

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen features should remain deterministic during fine-tuning.
        self.physical.eval()
        self.rotation.train(mode)
        return self


def load_kabsch(module: nn.Module, path: str | Path, device: torch.device) -> dict:
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("stage") != "rotation_kabsch":
        raise ValueError("expected a rotation_kabsch checkpoint")
    if state.get("architecture_contract") != module.contract_version:
        raise ValueError("incompatible weighted-Kabsch checkpoint")
    if int(state.get("seed", -1)) != 42:
        raise ValueError("this MVP fine-tuner expects the requested seed-42 checkpoint")
    module.load_state_dict(state["model"], strict=True)
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--global-checkpoint", required=True)
    parser.add_argument("--kabsch-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42, choices=(42,))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--gap-weight", type=float, default=1.0)
    parser.add_argument("--penetration-weight", type=float, default=2.0)
    parser.add_argument("--contact-velocity-weight", type=float, default=0.25)
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    options = TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws,
        learning_rate=args.lr, patience=args.patience, accumulation=4,
        lr_plateau_patience=2, lr_plateau_factor=0.5,
    )
    train_loader, validation_loader = loaders(
        args.dataset, manifest, args.seed, ("rigid", "soft_body"), options,
    )

    physical, _ = build_shared_modules(config, device)
    global_state = load_v5_stage(
        physical, args.global_checkpoint, "shared_global", device,
    )
    if int(global_state.get("seed", -1)) != args.seed:
        raise ValueError("global checkpoint seed does not match fine-tuning seed")
    freeze(physical)
    for parameter in physical.core.v42_com_head.parameters():
        parameter.requires_grad_(True)

    adapter = PointwiseKabschRotation(
        physical_dim=config.model.hidden_dim,
        hidden_dim=config.model.hidden_dim,
    ).to(device)
    load_kabsch(adapter, args.kabsch_checkpoint, device)
    module = FloorAwareGlobalMotion(physical, adapter).to(device)

    def step(batch):
        targets, _ = targets_and_stages(batch)
        global_output = physical(**model_inputs(batch))
        reference_shape, _, radius = centered_reference(
            batch["x1"], batch["input_mask"],
        )
        observed_step = batch["x1"] - batch["x0"]
        floor_gap = (
            global_output.ballistic_com[:, :, None, 2]
            + reference_shape[:, None, :, 2]
            - batch["floor_z"][:, None, None]
        )
        rotation, _, _ = adapter(
            global_output.physical_hidden, reference_shape, observed_step,
            floor_gap, batch["input_mask"], radius,
        )
        frame_valid = batch["target_mask"].any(2)
        rotation_valid = targets.valid_rotation & frame_valid
        com_loss = compute_v42_global_losses(
            global_output, batch, targets, com_weight=1.0, rotation_weight=2.0,
        ).com_total
        rotation_loss = kabsch_rotation_loss(
            rotation, targets.rotation, rotation_valid,
        ).total
        floor_loss = floor_consistency_loss(
            global_output.com, rotation, targets, batch["target_mask"],
            batch["floor_z"], gap_weight=args.gap_weight,
            penetration_weight=args.penetration_weight,
            contact_velocity_weight=args.contact_velocity_weight,
        ).total
        return com_loss + 2.0 * rotation_loss + floor_loss

    best = _fit(
        "floor_aware_global", module, train_loader, validation_loader, device,
        step, Path(args.output), args.seed, config, options,
        metadata={
            "initial_global_checkpoint": str(Path(args.global_checkpoint).resolve()),
            "initial_kabsch_checkpoint": str(Path(args.kabsch_checkpoint).resolve()),
            "trainable": "v42_com_head_and_pointwise_kabsch_adapter_only",
            "objective": "com+2*kabsch_rotation+gap+2*penetration+0.25*contact_velocity",
            "floor_target": "ground_truth_com_rotation_undeformed_rigid_envelope",
            "test_data_used": False,
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
