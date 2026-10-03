#!/usr/bin/env python3
"""Probes 2 and 3: does more observation help, and does per-point DINO help?

These are the two the design analysis put AHEAD of the multi-object build, because
both were measured as larger or more uncertain levers than collision handling.

  Probe 2  OBSERVATION BUDGET.  A linear probe found rank correlation rising from
           +0.292 at 2 observed frames to +0.596 at 12 -- the largest single
           effect any Kubric probe found, and an input change rather than an
           architecture change. This tests it with the real trunk.

  Probe 3  PER-POINT DINO.  The earlier probe averaged DINO over each object and
           predicted a scalar, finding nothing (+0.097, and worse than the mean
           baseline). That is not how the model uses DINO. This puts per-point
           features through `visual_dim`, the pathway they were designed for, so
           the negative result either survives a fair test or does not.

CONTROLLED THROUGHOUT
The target window is frames 8..23 in every cell, so a longer observation never
buys a shorter horizon. The analytic priors are still built from the last two
frames only, so extra history is measured on what it gives the *network*. Splits
are by asset. Same seed, same steps, same learning-rate schedule per cell.

Rotation targets come from the simulator's quaternions, not Kabsch.
Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import (
    canonical_targets, rotation_geodesic,
)
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS
from dino_mechanics_memory.training import seed_all

from .history_model import build_history_model
from .kubric_data import KubricObjects, quaternion_to_matrix

DEG = 180.0 / torch.pi
INPUT_KEYS = (
    "x0", "x1", "history", "input_mask", "reference", "dino", "dino_valid",
    "dt", "gravity", "floor_z", "neighbour_indices", "neighbour_mask",
    "rest_edge_vectors", "rest_edge_lengths", *BOUNDARY_KEYS,
)
_STOP = {"flag": False}


def _stop(signum, frame):  # noqa: ARG001
    _STOP["flag"] = True
    print(f"\n  signal {signum} received - saving at the next checkpoint", flush=True)


signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)


def collate(sample: dict, device) -> dict:
    return {
        key: (value[None].to(device) if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }


def exact_rotation(batch: dict) -> torch.Tensor:
    """Ground-truth rotation relative to the last observed frame, row-vector.

    Verified against `canonical_targets`' Kabsch rotation to within 0.08 deg, so
    this is the same quantity without an SVD in the target path.
    """
    future = quaternion_to_matrix(batch["true_quaternion"])         # [B,H,3,3]
    observed = quaternion_to_matrix(batch["observed_quaternion"][:, -1])
    return torch.einsum("bij,bhjk->bhik", observed.transpose(-1, -2), future)


def model_feed(batch: dict, history_frames: int) -> dict:
    feed = {key: batch[key] for key in INPUT_KEYS if key in batch}
    if not history_frames:
        feed.pop("history", None)
    return feed


@torch.no_grad()
def evaluate(model, batches, history_frames: int) -> tuple[float, float]:
    """Mean rotation error, and the identity-hedge baseline, in degrees."""
    was_training = model.training
    model.eval()
    total = hedge = 0.0
    for batch in batches:
        output = model(**model_feed(batch, history_frames))
        truth = exact_rotation(batch)
        valid = batch["target_mask"].any(2)
        divisor = valid.sum().clamp_min(1)
        total += float(
            (rotation_geodesic(output.rotation, truth) * DEG * valid).sum() / divisor
        )
        eye = torch.eye(3, device=truth.device, dtype=truth.dtype).expand_as(truth)
        hedge += float(
            (rotation_geodesic(eye, truth) * DEG * valid).sum() / divisor
        )
    if was_training:
        model.train()
    count = max(len(batches), 1)
    return total / count, hedge / count


def run_cell(args, device, config, history_frames: int, visual_dim: int,
             train, validation, rotation_history: bool = False) -> dict:
    observed = history_frames + 2
    name = f"obs{observed}_dino{visual_dim}" + ("_rot" if rotation_history else "")
    print(f"\n=== {name}  ({observed} observed frames, visual_dim={visual_dim}) ===",
          flush=True)
    seed_all(args.seed)
    model = build_history_model(
        config, device, history_frames, visual_dim, frames=args.horizon,
        rotation_history=rotation_history,
    )
    model.gradient_checkpointing = False
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    steps = min(args.passes * len(train), args.max_steps)
    interval = args.check_every or max(100, steps // 16)
    print(f"  {parameters:,} params, {len(train)} episodes, {steps} steps", flush=True)

    def schedule(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(args.warmup, 1)
        progress = (step - args.warmup) / max(steps - args.warmup, 1)
        return args.min_lr + (args.lr - args.min_lr) * 0.5 * (
            1 + math.cos(math.pi * min(progress, 1.0))
        )

    curve, best = [], float("inf")
    start = time.time()
    for step in range(steps):
        rate = schedule(step)
        for group in optimizer.param_groups:
            group["lr"] = rate
        batch = train[step % len(train)]
        optimizer.zero_grad(set_to_none=True)
        output = model(**model_feed(batch, history_frames))
        truth = exact_rotation(batch)
        valid = batch["target_mask"].any(2)
        weight = valid.to(output.rotation.dtype)
        # Chordal on the matrix, so no SVD enters the training graph, plus the
        # provisional pose the two-pass design supervises.
        error = (output.rotation - truth).square().sum((-1, -2)) / 8.0
        provisional = (
            output.provisional_rotation - truth
        ).square().sum((-1, -2)) / 8.0
        rotation = ((error + 0.5 * provisional) * weight).sum() / weight.sum().clamp_min(1)
        com = (
            (output.com - batch["target"].mean(2)).square().sum(-1) * weight
        ).sum() / weight.sum().clamp_min(1)
        (rotation + 0.25 * com).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % interval == 0 or _STOP["flag"]:
            held, hedge = evaluate(model, validation, history_frames)
            best = min(best, held)
            curve.append({"step": step + 1, "validation_degrees": held,
                          "lr": rate,
                          "elapsed_minutes": (time.time() - start) / 60.0})
            print(f"    step {step+1:>5}  validation {held:6.2f}°  "
                  f"(hedge {hedge:.2f}°)  lr {rate:.1e}  "
                  f"[{(time.time()-start)/60:5.1f}m]", flush=True)
            if _STOP["flag"]:
                break

    held, hedge = evaluate(model, validation, history_frames)
    return {
        "cell": name, "observed_frames": observed, "visual_dim": visual_dim,
        "rotation_history": rotation_history,
        "parameters": parameters, "steps": steps,
        "validation_degrees": held, "best_validation_degrees": best,
        "identity_hedge_degrees": hedge, "curve": curve,
        "interrupted": _STOP["flag"],
        "elapsed_minutes": (time.time() - start) / 60.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--validation-episodes", type=int, default=64)
    parser.add_argument("--passes", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=8000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--predict-from", type=int, default=8)
    parser.add_argument("--check-every", type=int, default=0)
    parser.add_argument("--cells", default="2:0,4:0,8:0,2:32",
                        help="observed_frames:visual_dim, comma separated")
    args = parser.parse_args()

    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    cells = []
    for spec in args.cells.split(","):
        parts = spec.split(":")
        cells.append((int(parts[0]), int(parts[1]),
                      len(parts) > 2 and parts[2] == "rot"))

    results = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for observed, visual_dim, rotation_history in cells:
        # Each cell needs its own loader: the observation budget changes what is
        # read, but predict_from keeps the target window identical.
        train_pool = KubricObjects(
            args.root, "train", observed_frames=observed,
            predict_from=args.predict_from, limit=args.episodes,
        )
        validation_pool = KubricObjects(
            args.root, "validation", observed_frames=observed,
            predict_from=args.predict_from, limit=args.validation_episodes,
        )
        print(f"\n  loading {len(train_pool)} train / {len(validation_pool)} "
              f"validation objects "
              f"({len(train_pool.assets)}/{len(validation_pool.assets)} assets)",
              flush=True)
        train = [collate(train_pool[i], device) for i in range(len(train_pool))]
        validation = [collate(validation_pool[i], device)
                      for i in range(len(validation_pool))]
        results.append(run_cell(
            args, device, config, observed - 2, visual_dim, train, validation,
            rotation_history,
        ))
        output.write_text(json.dumps({
            "probe": "k5_budget_and_dino",
            "complete": not _STOP["flag"] and len(results) == len(cells),
            "predict_from": args.predict_from, "horizon": args.horizon,
            "seed": args.seed, "sealed_test_used": False,
            "results": results,
        }, indent=2) + "\n")
        del train, validation
        if _STOP["flag"]:
            break

    print("\n" + "=" * 62)
    print(f"  {'cell':>16} {'params':>10} {'validation':>11} {'best':>8}")
    print(f"  {'-'*16} {'-'*10} {'-'*11} {'-'*8}")
    for row in results:
        print(f"  {row['cell']:>16} {row['parameters']:>10,} "
              f"{row['validation_degrees']:>10.2f}° {row['best_validation_degrees']:>7.2f}°")
    base = next((r for r in results if r["cell"] == "obs2_dino0"), None)
    if base:
        print(f"\n  against the 2-frame geometry-only baseline "
              f"({base['best_validation_degrees']:.2f}°):")
        for row in results:
            if row is base:
                continue
            delta = base["best_validation_degrees"] - row["best_validation_degrees"]
            print(f"    {row['cell']:>16} {delta:+.2f}°")
    print(f"\n  wrote {output}")


if __name__ == "__main__":
    main()
