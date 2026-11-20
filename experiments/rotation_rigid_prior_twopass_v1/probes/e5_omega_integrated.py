#!/usr/bin/env python3
"""E5: train the integrated angular-velocity trunk, or its matched control.

`--model omega` selects `OmegaIntegratedPhysicalModel`; `--model twopass`
selects the unchanged baseline `RigidPriorTwoPassPhysicalModel`. Both are driven
by the same loss code, the same loaders and the same schedule, so an arm pair
differs only in the declared respects.

Validation only; the sealed test is never loaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.training import TrainOptions, _fit, loaders, seed_all

from ..train import build_model as build_twopass
from .omega_integrated_model import OmegaIntegratedPhysicalModel
from .variant_losses import VARIANTS, Variant, variant_loss

STAGE = "rotation_omega_integrated_v1"
DEG = 180.0 / torch.pi

# Architecture arm plus the angular supervision that only becomes meaningful
# once rotation is an integrated angular velocity. E2 showed the stock angular
# terms contribute 0.36% of the objective at the pi normalisation, so the
# scaled variant is the one that actually supervises omega.
EXTRA_VARIANTS = {
    "omega_baseline_loss": Variant("omega_baseline_loss"),
    "omega_angular": Variant("omega_angular", angular_scale=0.05),
    "omega_angular_chordal": Variant(
        "omega_angular_chordal", metric="chordal", angular_scale=0.05,
    ),
}
ALL_VARIANTS = {**VARIANTS, **EXTRA_VARIANTS}


def build(model_kind: str, config: V5Config, device, gate_bias: float = 2.0):
    if model_kind == "twopass":
        return build_twopass(config, device)
    values = config.model
    return OmegaIntegratedPhysicalModel(
        hidden_dim=values.hidden_dim,
        frames=values.frames,
        dropout=values.dropout,
        blocks=values.blocks,
        heads=values.heads,
        boundary_message_dim=values.boundary_message_dim,
        boundary_top_k=values.boundary_top_k,
        gate_bias=gate_bias,
    ).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--model", default="omega", choices=("omega", "twopass"))
    parser.add_argument("--arm", default="omega_angular", choices=sorted(ALL_VARIANTS))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=120)
    # Untuned knob. sigmoid(gate_bias) is the gate's starting value: 2.0 -> 0.88
    # (near free flight, responsive), 4.0 -> 0.98 (closer to the pure prior but
    # on the sigmoid's flat tail). A single-episode probe did not separate them
    # cleanly; worth a second look if this arm underperforms.
    parser.add_argument("--gate-bias", type=float, default=2.0)
    args = parser.parse_args()

    variant = ALL_VARIANTS[args.arm]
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
    model = build(args.model, config, device, args.gate_bias)

    def step(batch):
        targets, stages = targets_and_stages(batch)
        output = model(**model_inputs(batch))
        total, metrics = variant_loss(
            output, batch, variant, targets,
            rotation_frame_weights=stages.weights[:, 1:],
            com_weight=options.global_com_weight,
            rotation_weight=options.global_rotation_weight,
        )
        with torch.no_grad():
            # The diagnostic that actually shows whether angular dynamics were
            # learned: predicted vs target per-step angular speed, and the gate.
            valid = targets.valid_rotation
            def speed(rotation):
                relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
                eye = torch.eye(
                    3, device=rotation.device, dtype=rotation.dtype,
                ).expand_as(relative)
                return rotation_geodesic(eye, relative) * DEG
            pair = valid[:, 1:] & valid[:, :-1]
            divisor = pair.sum().clamp_min(1)
            metrics["predicted_step_speed"] = float(
                (speed(output.rotation) * pair).sum() / divisor
            )
            metrics["target_step_speed"] = float(
                (speed(targets.rotation) * pair).sum() / divisor
            )
            if hasattr(output, "final_gate"):
                metrics["omega_gate_mean"] = float(
                    (output.final_gate * valid).sum() / valid.sum().clamp_min(1)
                )
                metrics["omega_gate_last10"] = float(
                    (output.final_gate[:, -10:] * valid[:, -10:]).sum()
                    / valid[:, -10:].sum().clamp_min(1)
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
            "experiment": "e5_omega_integrated",
            "model": args.model,
            "arm": args.arm,
            "gate_bias": args.gate_bias,
            "variant": variant.__dict__,
            "architecture_contract": getattr(model, "contract_version", None),
            "sealed_test_used": False,
            "promotion_status": "diagnostic_only",
        },
    )
    print(f"model={args.model} arm={args.arm} best_validation={best:.8f}")


if __name__ == "__main__":
    main()
