#!/usr/bin/env python3
"""E1: rotation predictability floor and axis/magnitude decomposition.

Read-only probe against a frozen two-pass checkpoint. Answers two questions the
existing evaluators cannot:

1. How much of the model's rotation accuracy is better than a predictor that
   uses no per-episode information at all (identity, or the leave-one-out
   Frechet mean of cohort targets at that horizon)?
2. Is the residual error dominated by rotation *magnitude* or rotation *axis*?

No weights are modified and the sealed test is never loaded.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import (
    rotation_geodesic,
    rotation_matrix_to_vector,
    rotation_vector_to_matrix,
)
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset,
    load_manifest,
    model_inputs,
    targets_and_stages,
)

from ..train import build_model, load_experiment_checkpoint

DEG = 180.0 / torch.pi
KEY_HORIZONS = (1, 8, 16, 30, 40, 59)


def project_so3(matrices: torch.Tensor) -> torch.Tensor:
    """Nearest proper rotation to an arbitrary 3x3 matrix (chordal mean)."""
    u, _, vh = torch.linalg.svd(matrices.double())
    correction = torch.ones(*matrices.shape[:-2], 3, dtype=torch.float64)
    correction[..., -1] = torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0)
    return u @ torch.diag_embed(correction) @ vh


def axis_angle(rotation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    vector = rotation_matrix_to_vector(rotation)
    angle = torch.linalg.vector_norm(vector, dim=-1)
    axis = vector / angle[..., None].clamp_min(1e-8)
    return axis, angle


def geo_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return rotation_geodesic(a, b) * DEG


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="cpu")
    # Pointing this at "train" measures fitting error in EVAL mode (dropout off,
    # whole split), which the training-loop metric cannot: that one runs with
    # dropout active on 120 sampled draws, so it is both noisy and inflated.
    parser.add_argument("--split", default="validation",
                        choices=("validation", "train"))
    parser.add_argument("--family", default="all",
                        choices=("rigid", "soft_body", "all"))
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    model = build_model(config, device)
    state = load_experiment_checkpoint(model, args.checkpoint, device)
    model.eval()
    families = None if args.family == "all" else (args.family,)
    validation = dataset(
        args.dataset, manifest, args.split,
        families=families, seed=state["seed"],
    )

    records = []
    with torch.inference_mode():
        for index, sample in enumerate(validation):
            batch = {
                key: (value[None].to(device) if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            output = model(**model_inputs(batch))
            targets, _ = targets_and_stages(batch)
            records.append({
                "family": sample["family"],
                "uid": sample.get("uid", f"sample{index}"),
                "predicted": output.rotation[0].cpu().double(),
                "provisional": output.provisional_rotation[0].cpu().double(),
                "target": targets.rotation[0].cpu().double(),
                "prior": output.rigid_prior_rotation[0].cpu().double(),
                "valid": targets.valid_rotation[0].cpu(),
            })
            print(f"  forward {index + 1}/{len(validation)}", flush=True)

    frames = records[0]["target"].shape[0]
    identity = torch.eye(3, dtype=torch.float64).expand(frames, 3, 3)

    # Leave-one-out Frechet (chordal) mean of targets, per cohort and horizon.
    by_family = defaultdict(list)
    for record in records:
        by_family[record["family"]].append(record)
    for family, group in by_family.items():
        stacked = torch.stack([item["target"] for item in group])
        valid = torch.stack([item["valid"] for item in group]).double()
        weighted = stacked * valid[..., None, None]
        total = weighted.sum(0)
        count = valid.sum(0)
        for position, item in enumerate(group):
            loo_sum = total - weighted[position]
            loo_count = (count - valid[position]).clamp_min(1)
            item["frechet"] = project_so3(loo_sum / loo_count[:, None, None])

    rows = defaultdict(lambda: defaultdict(list))
    for record in records:
        valid = record["valid"]
        predicted, target = record["predicted"], record["target"]
        axis_p, angle_p = axis_angle(predicted)
        axis_t, angle_t = axis_angle(target)
        magnitude_oracle = rotation_vector_to_matrix(axis_p * angle_t[..., None])
        axis_oracle = rotation_vector_to_matrix(axis_t * angle_p[..., None])
        axis_gap = torch.acos(
            (axis_p * axis_t).sum(-1).clamp(-1.0, 1.0)
        ) * DEG

        # Per-step angular speed: if the model emits a near-constant rotation
        # across the horizon this is ~0 while the target's is not.
        def step_speed(rotation):
            relative = rotation[:-1].transpose(-1, -2) @ rotation[1:]
            eye = torch.eye(3, dtype=rotation.dtype).expand_as(relative)
            speed = geo_deg(eye, relative)
            return torch.cat((speed[:1], speed))

        series = {
            "model": geo_deg(predicted, target),
            "predicted_step_speed": step_speed(predicted),
            "target_step_speed": step_speed(target),
            "provisional": geo_deg(record["provisional"], target),
            "identity": geo_deg(identity, target),
            "frechet_loo": geo_deg(record["frechet"], target),
            "omega_prior": geo_deg(record["prior"], target),
            "oracle_magnitude": geo_deg(magnitude_oracle, target),
            "oracle_axis": geo_deg(axis_oracle, target),
            "axis_gap_degrees": axis_gap,
            "predicted_magnitude": geo_deg(identity, predicted),
            "target_magnitude": geo_deg(identity, target),
        }
        for family in (record["family"], "all"):
            for name, values in series.items():
                selected = values[valid]
                if selected.numel():
                    rows[family][name].append(float(selected.mean()))
                for horizon in KEY_HORIZONS:
                    step = horizon - 1
                    if step < frames and valid[step]:
                        rows[family][f"{name}@H{horizon}"].append(
                            float(values[step])
                        )

    report = {
        "probe": "e1_predictability_floor",
        "checkpoint": str(args.checkpoint),
        "stage": state["stage"],
        "seed": state["seed"],
        "split": args.split,
        "sealed_test_used": False,
        "episodes": len(records),
        "cohorts": {
            family: {
                name: sum(values) / len(values)
                for name, values in metrics.items()
            }
            for family, metrics in rows.items()
        },
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    order = [
        "model", "provisional", "identity", "frechet_loo", "omega_prior",
        "oracle_magnitude", "oracle_axis", "axis_gap_degrees",
        "predicted_magnitude", "target_magnitude",
        "predicted_step_speed", "target_step_speed",
    ]
    for family, metrics in report["cohorts"].items():
        print(f"\n=== {family} (n={len(by_family.get(family, records))}) ===")
        header = f"{'metric':>20} {'mean':>8}" + "".join(
            f"{'H' + str(h):>8}" for h in KEY_HORIZONS
        )
        print(header)
        print("-" * len(header))
        for name in order:
            cells = "".join(
                f"{metrics.get(f'{name}@H{h}', float('nan')):>8.1f}"
                for h in KEY_HORIZONS
            )
            print(f"{name:>20} {metrics.get(name, float('nan')):>8.1f}{cells}")


if __name__ == "__main__":
    main()
