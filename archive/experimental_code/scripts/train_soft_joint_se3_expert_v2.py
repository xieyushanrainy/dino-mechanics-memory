#!/usr/bin/env python3
"""Train fresh soft COM rebound and angular motion in one SE(3) layer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.material_routed_contact import soft_se3_contact_loss
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import TrainOptions, _fit, build_shared_modules, load_v5_stage, seed_all
from dino_mechanics_memory.trajectory_dataset import UIDBalancedSampler
from dino_mechanics_memory.unified_contact_corrector import UnifiedSE3ContactCorrectorV3
from train_soft_rebound_expert_mvp import dedicated_soft_manifest


def main():
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "global-checkpoint", "rigid-checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args(); seed_all(args.seed); device = torch.device(args.device)
    manifest = dedicated_soft_manifest(load_manifest(args.manifest))
    expected = {"train": 61, "validation": 13, "test": 12}
    actual = {split: len(manifest["splits"][split]) for split in expected}
    if actual != expected: raise ValueError(f"dedicated soft UID contract mismatch: {actual}")
    config = V5Config.from_dict(json.loads(args.config.read_text()))
    options = TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws, learning_rate=args.lr,
        patience=args.patience, accumulation=4, lr_plateau_patience=5,
        lr_plateau_factor=0.5, min_learning_rate=1e-6,
    )
    train_data = dataset(args.dataset, manifest, "train", families=("soft_body",), seed=args.seed)
    valid_data = dataset(args.dataset, manifest, "validation", families=("soft_body",), seed=args.seed)
    sampler = UIDBalancedSampler(train_data, args.draws, args.seed, family_balanced=False)
    train_loader = DataLoader(train_data, batch_size=1, sampler=sampler, num_workers=0)
    valid_loader = DataLoader(valid_data, batch_size=1, shuffle=False, num_workers=0)
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device); freeze(physical)
    rigid = UnifiedSE3ContactCorrectorV3(config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k).to(device)
    load_v5_stage(rigid, args.rigid_checkpoint, "unified_se3_contact_v3_linear", device); freeze(rigid)
    # Intentionally fresh: only the global physical proposal is reused. The
    # previous soft rebound checkpoint is neither loaded nor referenced.
    model = UnifiedSE3ContactCorrectorV3(config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k).to(device)
    for parameter in model.parameters(): parameter.requires_grad_(True)

    def step(batch):
        boundaries = ({key: batch[key] for key in BOUNDARY_KEYS}
                      if all(key in batch for key in BOUNDARY_KEYS) else floor_as_boundary(batch["floor_z"]))
        targets, _ = targets_and_stages(batch)
        with torch.no_grad():
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(batch["x1"], batch["input_mask"])
        output = model(
            baseline.com, baseline.rotation, shape, baseline.physical_hidden,
            batch["input_mask"], radius, observed_com, **boundaries,
        )
        loss = soft_se3_contact_loss(
            output, batch["target"], batch["target_mask"], targets,
            baseline.com, baseline.rotation, radius, observed_com,
            boundaries["boundary_point"], boundaries["boundary_normal"], boundaries["boundary_mask"],
        )
        return loss.total, loss.metrics()

    best = _fit(
        "soft_rebound_angular_joint_expert_fresh_v2", model, train_loader, valid_loader,
        device, step, args.output, args.seed, config, options,
        protected=(("shared_physical", physical), ("rigid_linear_expert", rigid)),
        metadata={
            "pipeline": "single_soft_se3_layer",
            "initialization": "fresh_corrector_on_frozen_global_base",
            "previous_soft_rebound_checkpoint_used": False,
            "global_trunk_frozen": True, "rigid_expert_frozen": True,
            "translation_and_rotation_jointly_trainable": True,
            "rotation_confidence": "inverse_kabsch_deformation_residual_v1",
            "sealed_test_used": False, "uid_counts": actual,
        },
        include_initial_checkpoint=True,
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__": main()
