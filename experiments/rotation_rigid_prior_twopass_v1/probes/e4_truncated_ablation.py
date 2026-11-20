#!/usr/bin/env python3
"""E4: matched short-horizon ablation of the two-pass objective.

The baseline run's own history shows rotation is largely converged by epoch 30
(`final_rotation` 0.2521 at epoch 10, 0.2448 at epoch 30, 0.2390 at epoch 209),
so a truncated run separates arms without repeating a 10.9 hour training.

Every arm shares seed, data order, model size, optimiser and schedule; arms
differ only in the declared `Variant` fields. Validation only; sealed test is
never loaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dataclasses import replace

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import TrainOptions, _fit, loaders, seed_all

from ..train import build_model
from .variant_losses import VARIANTS, variant_loss

STAGE = "rotation_twopass_variant_ablation_v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--arm", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--accumulation", type=int, default=4)
    # Defaults to --epochs, which disables early stopping and preserves the
    # truncated-sweep behaviour. Set it to run to convergence instead, with
    # --epochs acting as a ceiling.
    parser.add_argument("--patience", type=int, default=None)
    # The validation loader walks all 416 rollouts every epoch, which was
    # 84% of a measured 838 s epoch. Capping it to a fixed prefix keeps the
    # comparison identical across arms at a fraction of the cost; the
    # absolute value is then a biased subset estimate, not a cohort mean.
    parser.add_argument("--max-batches", type=int, default=120)
    # Architecture arm. E1b shows the observed inter-frame rotation predicts
    # H1 rotation to 1.1 deg while the trained model scores 18.8 deg. This
    # composes the learned Kabsch rotation as a RESIDUAL on the integrated
    # observed-omega prior instead of predicting absolute orientation. The
    # Kabsch motion head is zero-initialised, so the model *starts* exactly
    # at the omega prior and learns only the contact correction.
    parser.add_argument("--rotation-residual", action="store_true")
    args = parser.parse_args()

    variant = VARIANTS[args.arm]
    seed_all(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    options = TrainOptions(
        epochs=args.epochs,
        draws_per_epoch=args.draws,
        learning_rate=args.lr,
        patience=args.epochs if args.patience is None else args.patience,
        accumulation=args.accumulation,
        max_batches=args.max_batches if args.max_batches > 0 else None,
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
        if args.rotation_residual:
            # Row-vector convention: p' = p @ R_prior @ R_delta.
            composed = output.rigid_prior_rotation @ output.final_rotation
            shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
            output = replace(
                output,
                rotation=composed,
                position=output.com[:, :, None] + torch.einsum(
                    "bni,btij->btnj", shape, composed,
                ),
            )
        total, metrics = variant_loss(
            output, batch, variant, targets,
            rotation_frame_weights=stages.weights[:, 1:],
            com_weight=options.global_com_weight,
            rotation_weight=options.global_rotation_weight,
        )
        tensors = {
            key: torch.as_tensor(value, dtype=torch.float32)
            for key, value in metrics.items() if key != "total"
        }
        return total, tensors

    best = _fit(
        STAGE, model, train_loader, validation_loader, device, step,
        Path(args.output), args.seed, config, options,
        metadata={
            "experiment": "e4_truncated_ablation",
            "arm": args.arm,
            "rotation_residual": args.rotation_residual,
            "variant": variant.__dict__,
            "baseline": "rotation_rigid_prior_twopass_physical_v1/seed42",
            "sealed_test_used": False,
            "promotion_status": "diagnostic_only",
        },
    )
    print(f"arm={args.arm} best_validation={best:.8f}")


if __name__ == "__main__":
    main()
