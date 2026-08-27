#!/usr/bin/env python3
"""Train and evaluate an interaction-style rigid contact representation pilot."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import (
    ContactCorrectionOutput,
    contact_corrector_loss,
    point_plane_distance,
)
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import (
    build_shared_modules,
    load_v5_stage,
    seed_all,
)
from dino_mechanics_memory.unified_contact_corrector import (
    UnifiedSE3ContactCorrectorV3,
)
from dino_mechanics_memory.validation_panels import classify_boundary_panel

from .model import RigidInteractionLinearCorrector


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selected_indices(source, uid_limit: int | None, per_environment: int):
    permitted = set(source.uids[:uid_limit] if uid_limit else source.uids)
    counts = defaultdict(int)
    selected = []
    for index, row in enumerate(source.rows):
        key = (row["uid"], row["environment"])
        if row["uid"] in permitted and counts[key] < per_environment:
            selected.append(index)
            counts[key] += 1
    return selected


def _batch(sample: dict, device: torch.device) -> dict:
    return {
        key: (value[None].to(device) if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }


def _linear_loss(output, entry):
    return contact_corrector_loss(
        output,
        entry["target"], entry["target_mask"],
        entry["proposal_com"], entry["radius"],
        entry["boundary_point"], entry["boundary_normal"],
        entry["boundary_mask"], observed_com=entry["observed_com"],
        velocity_match_weight=1.0,
        rest_velocity_weight=5.0,
        tangential_rest_weight=5.0,
        terminal_drift_weight=2.0,
        robust_persistent_rest=True,
    )


def _candidate_output(model, entry):
    return model(
        entry["proposal_com"], entry["proposal_rotation"],
        entry["reference_shape"], entry["physical_hidden"],
        entry["point_mask"], entry["radius"], entry["observed_com"],
        entry["floor_z"], entry["boundary_point"],
        entry["boundary_normal"], entry["boundary_mask"],
        entry["boundary_velocity"],
    )


def _prepare_entries(
    source, indices, physical, current, include_current: bool,
):
    entries = []
    started = time.monotonic()
    device = next(physical.parameters()).device
    # These tensors become fixed inputs to a trainable candidate.  no_grad
    # avoids building the frozen-trunk graph while keeping ordinary tensors
    # that autograd may save when differentiating candidate parameters.
    with torch.no_grad():
        for position, index in enumerate(indices, 1):
            sample = source[index]
            batch = _batch(sample, device)
            baseline = physical(**model_inputs(batch))
            shape, observed_com, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            entry = {
                "uid": sample["uid"],
                "environment": sample["environment"],
                "target": batch["target"].detach(),
                "target_mask": batch["target_mask"].detach(),
                "proposal_com": baseline.com.detach(),
                "proposal_rotation": baseline.rotation.detach(),
                "proposal_position": baseline.position.detach(),
                "physical_hidden": baseline.physical_hidden.detach(),
                "reference_shape": shape.detach(),
                "observed_com": observed_com.detach(),
                "point_mask": batch["input_mask"].detach(),
                "radius": radius.detach(),
                "floor_z": batch["floor_z"].detach(),
                "boundary_point": batch["boundary_point"].detach(),
                "boundary_normal": batch["boundary_normal"].detach(),
                "boundary_mask": batch["boundary_mask"].detach(),
                "boundary_velocity": batch["boundary_velocity"].detach(),
            }
            entry["panel"] = classify_boundary_panel(
                sample["environment"], entry["target"],
                entry["target_mask"], radius, entry["boundary_point"],
                entry["boundary_normal"], entry["boundary_mask"],
            )
            if include_current:
                unified = current(
                    baseline.com, baseline.rotation, shape,
                    baseline.physical_hidden, batch["input_mask"], radius,
                    observed_com, boundary_point=batch["boundary_point"],
                    boundary_normal=batch["boundary_normal"],
                    boundary_mask=batch["boundary_mask"],
                    boundary_velocity=batch["boundary_velocity"],
                )
                entry["current"] = ContactCorrectionOutput(
                    unified.com.detach(), unified.position.detach(),
                    unified.contact_strength.detach(),
                    unified.minimum_distance.detach(),
                    (unified.com - baseline.com).detach(),
                )
            entries.append(entry)
            if position % 10 == 0 or position == len(indices):
                print(
                    f"[cache] {position}/{len(indices)} "
                    f"elapsed_seconds={time.monotonic() - started:.1f}",
                    flush=True,
                )
    return entries


def _episode_metrics(output, entry):
    point = torch.linalg.vector_norm(
        output.position - entry["target"], dim=-1,
    ) / entry["radius"][:, None, None]
    point_error = float(
        (point * entry["target_mask"]).sum()
        / entry["target_mask"].sum().clamp_min(1)
    )
    target_distance = point_plane_distance(
        entry["target"], entry["boundary_point"], entry["boundary_normal"],
    )
    valid = entry["target_mask"][..., None] & entry["boundary_mask"][:, None, None]
    target_minimum = target_distance.masked_fill(
        ~valid, torch.inf,
    ).amin((2, 3)) / entry["radius"][:, None]
    contact = target_minimum <= 0.02
    predicted_distance = point_plane_distance(
        output.position, entry["boundary_point"], entry["boundary_normal"],
    ).masked_fill(~valid, torch.inf).amin((2, 3)) / entry["radius"][:, None]
    false_floating = float(
        ((predicted_distance > 0.05) & contact).sum()
        / contact.sum().clamp_min(1)
    )
    target_com = (
        entry["target"] * entry["target_mask"][..., None]
    ).sum(2) / entry["target_mask"].sum(2, keepdim=True).clamp_min(1)
    target_speed = torch.linalg.vector_norm(
        target_com[:, 1:] - target_com[:, :-1], dim=-1,
    ) / entry["radius"][:, None]
    rest = contact[:, 1:] & (target_speed <= 0.01)
    speed = torch.linalg.vector_norm(
        output.com[:, 1:] - output.com[:, :-1], dim=-1,
    ) / entry["radius"][:, None]
    rest_speed = float((speed * rest).sum() / rest.sum().clamp_min(1))
    rest_moving = float(
        ((speed > 0.01) & rest).sum() / rest.sum().clamp_min(1)
    )
    return {
        "objective": float(_linear_loss(output, entry).total),
        "point_error": point_error,
        "false_floating_rate": false_floating,
        "rest_mean_com_speed": rest_speed,
        "rest_moving_frame_rate": rest_moving,
    }


def _bootstrap_difference(candidate, current, seed=42, draws=2000):
    candidate = np.asarray(candidate, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    difference = candidate - current
    generator = np.random.default_rng(seed)
    sampled = generator.choice(difference, size=(draws, len(difference)), replace=True)
    low, high = np.quantile(sampled.mean(1), (0.025, 0.975))
    return {
        "candidate_minus_current_mean": float(difference.mean()),
        "paired_bootstrap_95ci": [float(low), float(high)],
    }


def _evaluate(candidate, validation_entries):
    candidate.eval()
    raw = {
        "current_v3": defaultdict(list),
        "interaction": defaultdict(list),
    }
    panels = {
        "current_v3": defaultdict(lambda: defaultdict(list)),
        "interaction": defaultdict(lambda: defaultdict(list)),
    }
    with torch.inference_mode():
        for entry in validation_entries:
            outputs = {
                "current_v3": entry["current"],
                "interaction": _candidate_output(candidate, entry),
            }
            for name, output in outputs.items():
                for metric, value in _episode_metrics(output, entry).items():
                    raw[name][metric].append(value)
                    panels[name][entry["panel"]][metric].append(value)
    means = {
        name: {metric: float(np.mean(values)) for metric, values in metrics.items()}
        for name, metrics in raw.items()
    }
    paired = {
        metric: _bootstrap_difference(
            raw["interaction"][metric], raw["current_v3"][metric],
        )
        for metric in raw["interaction"]
    }
    panel_means = {
        name: {
            panel: {
                metric: float(np.mean(values))
                for metric, values in metrics.items()
            }
            for panel, metrics in values.items()
        }
        for name, values in panels.items()
    }
    return means, paired, panel_means


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in (
        "dataset", "manifest", "config", "global-checkpoint",
        "current-corrector-checkpoint", "output",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--train-uids", type=int, default=32)
    parser.add_argument("--train-rollouts-per-environment", type=int, default=1)
    parser.add_argument("--validation-rollouts-per-environment", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(
        physical, args.global_checkpoint, "shared_global", device,
    )
    physical.eval()
    for parameter in physical.parameters():
        parameter.requires_grad_(False)
    current = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim,
        boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    load_v5_stage(
        current, args.current_corrector_checkpoint,
        "unified_se3_contact_v3_linear", device,
    )
    current.eval()

    train_source = dataset(
        args.dataset, manifest, "train", families=("rigid",), seed=args.seed,
    )
    validation_source = dataset(
        args.dataset, manifest, "validation", families=("rigid",), seed=args.seed,
    )
    train_indices = _selected_indices(
        train_source, args.train_uids, args.train_rollouts_per_environment,
    )
    validation_indices = _selected_indices(
        validation_source, None, args.validation_rollouts_per_environment,
    )
    print(
        f"pilot train_samples={len(train_indices)} "
        f"validation_samples={len(validation_indices)}",
        flush=True,
    )
    train_entries = _prepare_entries(
        train_source, train_indices, physical, current, False,
    )
    validation_entries = _prepare_entries(
        validation_source, validation_indices, physical, current, True,
    )

    candidate = RigidInteractionLinearCorrector(
        physical_dim=config.model.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        candidate.parameters(), lr=args.learning_rate, weight_decay=1e-4,
    )
    best = float("inf")
    best_epoch = 0
    best_state = None
    bad_epochs = 0
    history = []
    generator = random.Random(args.seed)
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        candidate.train()
        order = list(range(len(train_entries)))
        generator.shuffle(order)
        train_total = 0.0
        for index in order:
            optimizer.zero_grad(set_to_none=True)
            predicted = _candidate_output(candidate, train_entries[index])
            loss = _linear_loss(predicted, train_entries[index]).total
            loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.0)
            optimizer.step()
            train_total += float(loss.detach())
        candidate.eval()
        with torch.inference_mode():
            validation_total = sum(
                float(_linear_loss(
                    _candidate_output(candidate, entry), entry,
                ).total)
                for entry in validation_entries
            ) / len(validation_entries)
        train_total /= len(train_entries)
        history.append({
            "epoch": epoch,
            "train": train_total,
            "validation": validation_total,
            "elapsed_seconds": time.monotonic() - started,
        })
        print(
            f"[interaction-pilot] epoch={epoch}/{args.epochs} "
            f"train={train_total:.6f} validation={validation_total:.6f} "
            f"elapsed_seconds={history[-1]['elapsed_seconds']:.1f}",
            flush=True,
        )
        if validation_total < best:
            best = validation_total
            best_epoch = epoch
            best_state = copy.deepcopy(candidate.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= args.patience:
            break
    candidate.load_state_dict(best_state)
    means, paired, panels = _evaluate(candidate, validation_entries)
    report = {
        "experiment": "rigid_interaction_contact_pilot_v1",
        "status": "complete",
        "scope": {
            "train_uids": args.train_uids,
            "train_samples": len(train_entries),
            "validation_uids": len(validation_source.uids),
            "validation_samples": len(validation_entries),
            "sealed_test_used": False,
        },
        "frozen": {
            "global_checkpoint": args.global_checkpoint,
            "global_sha256": _file_sha256(args.global_checkpoint),
            "current_corrector_checkpoint": args.current_corrector_checkpoint,
            "current_corrector_sha256": _file_sha256(
                args.current_corrector_checkpoint
            ),
        },
        "candidate": {
            "architecture_contract": candidate.contract_version,
            "best_epoch": best_epoch,
            "best_validation_objective": best,
        },
        "metrics": means,
        "paired_differences": paired,
        "panels": panels,
        "history": history,
    }
    torch.save({
        "contract": candidate.contract_version,
        "seed": args.seed,
        "model": candidate.state_dict(),
        "report": {key: value for key, value in report.items() if key != "history"},
    }, output / "best.pt")
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
