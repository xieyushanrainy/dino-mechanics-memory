#!/usr/bin/env python3
"""E2: where the rotation gradient budget actually goes.

Measures, on real validation batches with frozen baseline weights:

* per-frame ``||dL/dR_t||_F`` bucketed by that frame's rotation error angle,
  which tests whether the geodesic objective spends its gradient on frames that
  are already correct;
* the share of the pre-clip gradient norm contributed by near-correct frames;
* unclipped per-module parameter gradient norms, which tests whether the Kabsch
  SVD backward starves ``motion``/``confidence``;
* the same quantities under alternative objectives.

No optimizer step is ever taken.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import (
    rotation_chordal,
    rotation_geodesic,
    rotation_matrix_to_vector,
)
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset,
    load_manifest,
    model_inputs,
    targets_and_stages,
)

from ..train import build_model, load_experiment_checkpoint

DEG = 180.0 / math.pi
BUCKETS = [(0, 5), (5, 15), (15, 30), (30, 60), (60, 90), (90, 135), (135, 180)]
MODULES = (
    "initial_node", "initial_graph", "token", "blocks", "com_head",
    "provisional_kabsch.body", "provisional_kabsch.motion",
    "provisional_kabsch.confidence", "boundary", "boundary_to_point",
    "boundary_to_com", "final_kabsch.body", "final_kabsch.motion",
    "final_kabsch.confidence",
)


def relative_vector(rotation):
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    return rotation_matrix_to_vector(relative)


def huber(values, mask, beta):
    raw = torch.nn.functional.smooth_l1_loss(
        values, torch.zeros_like(values), reduction="none", beta=beta,
    )
    while mask.ndim < raw.ndim:
        mask = mask[..., None]
    weight = mask.to(raw.dtype)
    return (raw * weight).sum() / weight.expand_as(raw).sum().clamp_min(1)


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def rotation_objective(output, targets, mask, variant, radius):
    """Rotation-only objective under one of the tested variants."""
    if variant["metric"] == "geodesic":
        final = rotation_geodesic(output.rotation, targets.rotation) / math.pi
        provisional = rotation_geodesic(
            output.provisional_rotation, targets.rotation,
        ) / math.pi
    else:
        # Normalised to the same 0..1 range as geodesic/pi.
        final = rotation_chordal(output.rotation, targets.rotation) / 4.0
        provisional = rotation_chordal(
            output.provisional_rotation, targets.rotation,
        ) / 4.0
    total = masked_mean(final, mask) + 0.5 * masked_mean(provisional, mask)

    pair = mask[:, 1:] & mask[:, :-1]
    beta = variant["angular_beta"]
    predicted_omega = relative_vector(output.rotation)
    target_omega = relative_vector(targets.rotation)
    angular = huber((predicted_omega - target_omega) / math.pi, pair, beta)
    total = total + 0.25 * angular

    auxiliary = torch.zeros((), dtype=total.dtype)
    if variant["offset_auxiliary"]:
        normalized = targets.reference_shape / radius[:, None, None]
        desired = torch.einsum(
            "bni,btij->btnj", normalized, targets.rotation,
        ) - normalized[:, None]
        auxiliary = huber(
            output.final_offset - desired, mask[..., None].expand_as(
                output.final_offset[..., 0]
            ), 0.01,
        )
        total = total + 0.5 * auxiliary
    return total, angular.detach(), auxiliary.detach()


def module_gradients(model):
    totals = defaultdict(float)
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = float(parameter.grad.norm()) ** 2
        for module in MODULES:
            if name == module or name.startswith(module + "."):
                totals[module] += value
                break
    return {name: math.sqrt(value) for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    model = build_model(config, device)
    state = load_experiment_checkpoint(model, args.checkpoint, device)
    model.eval()
    model.gradient_checkpointing = False
    validation = dataset(
        args.dataset, manifest, "validation", seed=state["seed"],
    )

    variants = {
        "geodesic_current": {
            "metric": "geodesic", "angular_beta": 0.01, "offset_auxiliary": False,
        },
        "chordal": {
            "metric": "chordal", "angular_beta": 0.01, "offset_auxiliary": False,
        },
        "geodesic_beta1e-3": {
            "metric": "geodesic", "angular_beta": 1e-3, "offset_auxiliary": False,
        },
        "geodesic_offset_aux": {
            "metric": "geodesic", "angular_beta": 0.01, "offset_auxiliary": True,
        },
        "chordal_offset_aux_beta1e-3": {
            "metric": "chordal", "angular_beta": 1e-3, "offset_auxiliary": True,
        },
    }
    results = {
        name: {
            "bucket_gradient": defaultdict(float),
            "bucket_frames": defaultdict(int),
            "module": defaultdict(float),
            "total_norm": [],
            "angular_term": [],
            "auxiliary_term": [],
        }
        for name in variants
    }

    # Stratified in a single pass: keep every stride-th rigid episode so one
    # high-rotation UID's rollouts cannot dominate the error distribution.
    stride = max(args.stride, 1)
    print(f"sampling every {stride}th rigid episode, target {args.episodes}",
          flush=True)

    rigid_seen = 0
    rigid_index = -1
    error_histogram = defaultdict(int)
    for sample in validation:
        if sample["family"] != "rigid":
            continue
        rigid_index += 1
        if rigid_index % stride or rigid_seen >= args.episodes:
            continue
        rigid_seen += 1
        batch = {
            key: (value[None].to(device) if torch.is_tensor(value) else [value])
            for key, value in sample.items()
        }
        targets, _ = targets_and_stages(batch)
        mask = targets.valid_rotation & batch["target_mask"].any(2)

        for name, variant in variants.items():
            model.zero_grad(set_to_none=True)
            output = model(**model_inputs(batch))
            output.rotation.retain_grad()
            total, angular, auxiliary = rotation_objective(
                output, targets, mask, variant, targets.radius,
            )
            total.backward()

            error = (
                rotation_geodesic(output.rotation, targets.rotation) * DEG
            ).detach()[0]
            per_frame = output.rotation.grad[0].flatten(1).norm(dim=1)
            record = results[name]
            for frame in range(per_frame.shape[0]):
                if not bool(mask[0, frame]):
                    continue
                angle = float(error[frame])
                for low, high in BUCKETS:
                    if low <= angle < high or (high == 180 and angle >= 180):
                        record["bucket_gradient"][f"{low}-{high}"] += float(
                            per_frame[frame]
                        )
                        record["bucket_frames"][f"{low}-{high}"] += 1
                        if name == "geodesic_current":
                            error_histogram[f"{low}-{high}"] += 1
                        break
            for module, value in module_gradients(model).items():
                record["module"][module] += value
            record["total_norm"].append(float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"),
                )
            ))
            record["angular_term"].append(float(angular))
            record["auxiliary_term"].append(float(auxiliary))
        print(f"  episode {rigid_seen}/{args.episodes}", flush=True)

    report = {
        "probe": "e2_gradient_budget",
        "episodes": rigid_seen,
        "sampling": "stratified stride over rigid validation population",
        "error_histogram": dict(error_histogram),
        "variants": {},
    }
    for name, record in results.items():
        gradient = dict(record["bucket_gradient"])
        total_gradient = sum(gradient.values()) or 1.0
        report["variants"][name] = {
            "bucket_gradient_share": {
                key: value / total_gradient for key, value in gradient.items()
            },
            "bucket_frames": dict(record["bucket_frames"]),
            "bucket_mean_gradient": {
                key: value / max(record["bucket_frames"][key], 1)
                for key, value in gradient.items()
            },
            "module_gradient_norm": {
                key: value / max(rigid_seen, 1)
                for key, value in record["module"].items()
            },
            "mean_total_parameter_grad_norm": (
                sum(record["total_norm"]) / max(len(record["total_norm"]), 1)
            ),
            "mean_angular_term": (
                sum(record["angular_term"]) / max(len(record["angular_term"]), 1)
            ),
            "mean_auxiliary_term": (
                sum(record["auxiliary_term"]) / max(len(record["auxiliary_term"]), 1)
            ),
        }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    for name, values in report["variants"].items():
        print(f"\n=== {name} ===")
        print(f"  total param grad norm (pre-clip): "
              f"{values['mean_total_parameter_grad_norm']:.4f}")
        print(f"  angular term: {values['mean_angular_term']:.6f}   "
              f"offset aux: {values['mean_auxiliary_term']:.6f}")
        print(f"  {'err bucket':>12} {'frames':>7} {'grad share':>11} {'mean grad':>11}")
        for low, high in BUCKETS:
            key = f"{low}-{high}"
            if key in values["bucket_frames"]:
                print(f"  {key + ' deg':>12} {values['bucket_frames'][key]:>7} "
                      f"{values['bucket_gradient_share'][key]:>10.1%} "
                      f"{values['bucket_mean_gradient'][key]:>11.3e}")
        print("  module grad norms:")
        for module, value in sorted(
            values["module_gradient_norm"].items(), key=lambda kv: -kv[1]
        ):
            print(f"    {module:>32} {value:>12.3e}")


if __name__ == "__main__":
    main()
