#!/usr/bin/env python3
"""Stage 2: train the angular path of the V3 rigid contact expert.

The selected expert was trained linear-only: `train_final_rigid_linear_v2.py`
re-enables `input`, `linear_recurrent`, `velocity_delta`, `linear_activation`
and leaves `angular_recurrent`, `axis_angle` and `angular_activation` frozen at
their zero initialisation, so `angle_delta == 0` for every frame.

This stage resumes from that selected checkpoint and unfreezes ONLY the angular
modules. The linear path stays frozen, so COM behaviour -- the part that is
already validated and deployed -- is preserved bit-for-bit and the only thing
that can change is orientation. That isolation is the point: it makes any
regression attributable to rotation alone.

Objective is `unified_contact_loss` (which already carries rotation, late
rotation, angular velocity, spin preservation, support gap, tail floating,
penetration and pre-contact preservation) plus the static-stability term that
nothing in the repository currently expresses.

Rigid episodes only. Validation only; the sealed test is never loaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest, model_inputs
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.canonical_geometry import canonical_targets
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import (
    TrainOptions, _fit, build_shared_modules, load_v5_stage, loaders, seed_all,
)
from dino_mechanics_memory.unified_contact_corrector import (
    UnifiedSE3ContactCorrectorV3, unified_contact_loss,
)

from .stability import resting_frames, stability_loss

STAGE = "unified_se3_contact_v3_angular"
ANGULAR_MODULES = ("angular_recurrent", "axis_angle", "angular_activation")


def set_angular_trainable(model) -> list[str]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = []
    for name in ANGULAR_MODULES:
        for parameter_name, parameter in getattr(model, name).named_parameters():
            parameter.requires_grad_(True)
            trainable.append(f"{name}.{parameter_name}")
    return trainable


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "global-checkpoint",
                 "linear-checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seed", type=int, default=42, choices=(42, 123, 456))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--stability-weight", type=float, default=1.0)
    # Sharpness of the soft unstable-frame count. Small = closer to the true
    # threshold count but a narrower gradient band; large = smoother but less
    # targeted at the frames that actually cross.
    parser.add_argument("--stability-temperature", type=float, default=0.1)
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    options = TrainOptions(
        epochs=args.epochs, draws_per_epoch=args.draws, learning_rate=args.lr,
        patience=args.patience, accumulation=4, lr_plateau_patience=5,
        lr_plateau_factor=0.5, min_learning_rate=1e-6,
        max_batches=args.max_batches if args.max_batches > 0 else None,
    )
    train_loader, validation_loader = loaders(
        args.dataset, manifest, args.seed, ("rigid",), options,
    )
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical)

    model = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    state = torch.load(args.linear_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    trainable = set_angular_trainable(model)
    print(f"resumed linear expert from {args.linear_checkpoint}")
    print(f"trainable parameters ({len(trainable)}): {trainable}")

    def step(batch):
        boundaries = (
            {key: batch[key] for key in BOUNDARY_KEYS}
            if all(key in batch for key in BOUNDARY_KEYS)
            else floor_as_boundary(batch["floor_z"])
        )
        with torch.no_grad():
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            targets = canonical_targets(
                batch["x1"], batch["target"],
                batch["input_mask"], batch["target_mask"],
            )
            resting = resting_frames(
                batch["target"], batch["target_mask"], radius,
                boundaries["boundary_point"], boundaries["boundary_normal"],
                boundaries["boundary_mask"],
            )
        output = model(
            baseline.com, baseline.rotation, shape, baseline.physical_hidden,
            batch["input_mask"], radius, observed_com, **boundaries,
        )
        loss = unified_contact_loss(
            output, batch["target"], batch["target_mask"],
            targets.rotation, targets.valid_rotation,
            baseline.com, baseline.rotation, radius, observed_com,
            boundaries["boundary_point"], boundaries["boundary_normal"],
            boundaries["boundary_mask"],
            tangential_rest_weight=5.0, floor_tangential_rest_weight=5.0,
        )
        stability = stability_loss(
            output.position, output.com, batch["input_mask"], radius,
            boundaries["boundary_point"], boundaries["boundary_normal"],
            boundaries["boundary_mask"], resting,
            temperature=args.stability_temperature,
        )
        total = loss.total + args.stability_weight * stability.loss
        metrics = dict(loss.metrics())
        metrics.update({
            "stability_loss": stability.loss.detach(),
            "support_margin": stability.margin,
            "unstable_rest_fraction": stability.unstable_fraction,
            "resting_frames": stability.resting_frames,
            "floating_rest_fraction": stability.floating_rest_fraction,
        })
        return total, metrics

    best = _fit(
        STAGE, model, train_loader, validation_loader, device, step,
        Path(args.output), args.seed, config, options,
        protected=(("shared_physical", physical),),
        metadata={
            "experiment": "angular_contact_expert_v1",
            "pipeline": "final_material_routed_rigid_path_v2",
            "optimization_stage": "angular_only",
            "resumed_from_linear": str(args.linear_checkpoint),
            "trainable_modules": list(ANGULAR_MODULES),
            "stability_weight": args.stability_weight,
            "stability_temperature": args.stability_temperature,
            "learning_rate": args.lr,
            "selection_population": "rigid_only",
            "router_change_required": "RotationPreservingRoutedPath",
            "test_data_used": False,
            "promotion_status": "experimental_only",
        },
    )
    print(f"best_validation={best:.8f}")


if __name__ == "__main__":
    main()
