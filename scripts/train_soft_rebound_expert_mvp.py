#!/usr/bin/env python3
"""Train a soft-only COM/rebound expert with frozen global and rigid experts."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.material_routed_contact import DEDICATED_SOFT_ROOTS, soft_rebound_loss
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, seed_all,
)
from dino_mechanics_memory.trajectory_dataset import UIDBalancedSampler
from dino_mechanics_memory.unified_contact_corrector import UnifiedSE3ContactCorrectorV3


def dedicated_soft_manifest(manifest: dict) -> dict:
    value = copy.deepcopy(manifest)
    for split in ("train", "validation", "test"):
        value["splits"][split] = [
            row for row in value["splits"][split]
            if row["cohort"] == "soft_inclusive"
            and {source["source_root"] for source in row["environments"].values()}
            <= DEDICATED_SOFT_ROOTS
        ]
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "global-checkpoint", "rigid-checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args()
    seed_all(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    soft_manifest = dedicated_soft_manifest(manifest)
    expected = {"train": 61, "validation": 13, "test": 12}
    actual = {split: len(soft_manifest["splits"][split]) for split in expected}
    if actual != expected:
        raise ValueError(f"dedicated soft UID contract mismatch: {actual} != {expected}")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    options = TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws,
        learning_rate=args.lr, patience=args.patience, accumulation=4,
        lr_plateau_patience=5, lr_plateau_factor=0.5,
        min_learning_rate=1e-6,
    )
    train_data = dataset(args.dataset, soft_manifest, "train", families=("soft_body",), seed=args.seed)
    validation_data = dataset(args.dataset, soft_manifest, "validation", families=("soft_body",), seed=args.seed)
    sampler = UIDBalancedSampler(train_data, args.draws, args.seed, family_balanced=False)
    train_loader = DataLoader(train_data, batch_size=1, sampler=sampler, num_workers=0)
    validation_loader = DataLoader(validation_data, batch_size=1, shuffle=False, num_workers=0)

    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical)
    rigid = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    load_v5_stage(rigid, args.rigid_checkpoint, "unified_se3_contact_v3_linear", device)
    freeze(rigid)
    soft = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    for parameter in soft.parameters():
        parameter.requires_grad_(False)
    for module in (soft.input, soft.linear_recurrent, soft.velocity_delta, soft.linear_activation):
        for parameter in module.parameters():
            parameter.requires_grad_(True)

    def step(batch):
        boundaries = (
            {key: batch[key] for key in BOUNDARY_KEYS}
            if all(key in batch for key in BOUNDARY_KEYS)
            else floor_as_boundary(batch["floor_z"])
        )
        with torch.no_grad():
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(batch["x1"], batch["input_mask"])
        output = soft(
            baseline.com, baseline.rotation, shape, baseline.physical_hidden,
            batch["input_mask"], radius, observed_com, **boundaries,
        )
        loss = soft_rebound_loss(
            output, batch["target"], batch["target_mask"], baseline.com,
            radius, observed_com, boundaries["boundary_point"],
            boundaries["boundary_normal"], boundaries["boundary_mask"],
        )
        return loss.total, loss.metrics()

    best = _fit(
        "soft_rebound_linear_expert_mvp_v1", soft,
        train_loader, validation_loader, device, step, Path(args.output),
        args.seed, config, options,
        protected=(("shared_physical", physical), ("rigid_linear_expert", rigid)),
        metadata={
            "population": "dedicated_pure_soft_only",
            "uid_counts": actual,
            "environment_sampling": "floor_box_balanced",
            "rigid_expert_frozen": True,
            "global_trunk_frozen": True,
            "angular_correction": False,
            "test_data_used": False,
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
