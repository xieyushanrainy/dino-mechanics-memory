#!/usr/bin/env python3
"""K6: is Kubric's rotation multimodality EXPLOITABLE, or just unconditioned noise?

THE DECISION THIS INFORMS
Diffusion on Kubric is a week of work: a new manifest with asset-level splits, 24-frame
time embeddings, the sparse-cloud contact question, and the 68% of scenes that need
multi-object collision handling the model does not have. Before paying that, one
question has to be answered, and it can be answered in an afternoon.

K1 measured Kubric's outcome divergence as FLAT at 126-128 degrees across every
observation gap -- and 126.2 degrees for two COMPLETELY DIFFERENT objects. If the
conditional distribution really equals the marginal, a conditional generative model
learns the marginal and sampling from it is sampling random plausible rotations. E15's
null control already priced that on our data: eight random guesses at K=8's spread
score 58.06 deg, WORSE than not guessing. Random diversity in SO(3) is harmful.

So: does giving the model K answers buy anything on Kubric that random scatter does not?

  best-of-K falls with K AND clears the matched-spread null
      -> the multimodality is real and conditioned; diffusion is justified
  best-of-K flat, or no better than the null
      -> the conditional IS the marginal; a diffusion model would learn
         "random plausible rotation". Close it for the cost of one afternoon.

This is the exact structure that made E15 decisive on our data, ported to Kubric.

WHAT ELSE THIS MEASURES FOR FREE
The COMMITTED pose at each K -- the chordal mean of the K heads, i.e. what the model
would actually ship. On our data that stayed at the plateau while best-of-K fell, which
is the mean-collapse signature itself. If Kubric shows the same shape, the mechanism
demonstrably transfers across datasets, which is worth having regardless of the verdict.

READ `mode_spread_degrees` FIRST. If it is near zero the K heads collapsed into
duplicates, winner-take-all never ran, and a flat best-of-K says NOTHING. This is the
standard failure of WTA training and the run is void without checking it.

Rotation targets are the simulator's own quaternions, not a Kabsch fit. Sealed test is
not involved: this dataset has no such split, and the validation holdout is by ASSET,
so no object appears in both halves.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.training import seed_all

from experiments.rotation_rigid_prior_twopass_v1.probes.mixture_head import (
    MixtureKabschRotation, chordal_mean,
)

from .history_model import build_history_model
from .k5_budget_and_dino import collate, exact_rotation, model_feed
from .kubric_data import KubricObjects

DEG = 180.0 / math.pi


def build_mixture(config, device, heads: int, frames: int):
    """The k5 trunk with only the FINAL pose head widened to K branches.

    The provisional pose stays single: it builds the boundary graph, which is
    evaluated at one pose, so making it K-way multiplies the graph cost by K for no
    test value. Same choice as E15, and it keeps the capacity delta tiny -- the K
    heads share the body MLP and split only the output projections.
    """
    model = build_history_model(config, device, 0, 0, frames=frames)
    if heads > 1:
        model.final_kabsch = MixtureKabschRotation(
            config.model.hidden_dim, config.model.hidden_dim, heads=heads,
        ).to(device)
    return model


def chordal(predicted: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Squared Frobenius, normalised so 180 deg scores ~1. [B,T,3,3] -> [B,T]."""
    return (predicted - truth).square().sum((-1, -2)) / 8.0


def arm_loss(rotation, provisional, truth, weight) -> torch.Tensor:
    """The k5 objective, for one candidate rotation. Chordal, no arccos."""
    value = chordal(rotation, truth) + 0.5 * chordal(provisional, truth)
    return (value * weight).sum() / weight.sum().clamp_min(1)


@torch.no_grad()
def mixture_metrics(model, batches, heads: int) -> dict:
    """Committed error, best-of-K, spread across heads, and the per-head profile.

    The spread guards against silent collapse; the profile guards against a rising
    best-of-K that comes from ADDING BAD HEADS rather than covering the outcome
    distribution. E17 found five heads spanning 36.8 to 72.5 deg on our data, so min
    alone cannot tell those apart.
    """
    was_training = model.training
    model.eval()
    committed = best = spread = 0.0
    profile = np.zeros(heads)
    count = 0
    for batch in batches:
        output = model(**model_feed(batch, 0))
        truth = exact_rotation(batch)
        valid = batch["target_mask"].any(2)
        divisor = valid.sum().clamp_min(1)
        committed += float(
            (rotation_geodesic(output.rotation, truth) * DEG * valid).sum() / divisor
        )
        if heads > 1:
            stack = model.final_kabsch.stack                    # [B,K,T,3,3]
            error = rotation_geodesic(stack, truth[:, None]) * DEG   # [B,K,T]
            per_head = (error * valid[:, None]).sum(-1) / divisor    # [B,K]
            best += float(error.min(1).values.mul(valid).sum() / divisor)
            profile += per_head[0].cpu().numpy()
            # Mean pairwise geodesic between heads: how far apart the answers are.
            pair = rotation_geodesic(
                stack[:, :, None], stack[:, None, :],
            ) * DEG                                             # [B,K,K,T]
            off = ~torch.eye(heads, dtype=torch.bool, device=pair.device)
            spread += float(
                (pair.permute(0, 3, 1, 2)[:, :, off] * valid[..., None]).sum()
                / divisor.clamp_min(1) / max(heads * (heads - 1), 1)
            )
        else:
            best += float(
                (rotation_geodesic(output.rotation, truth) * DEG * valid).sum()
                / divisor
            )
            profile += committed / max(count + 1, 1)
        count += 1
    if was_training:
        model.train()
    n = max(count, 1)
    return {"committed": committed / n, "best_of_k": best / n,
            "spread": spread / n, "profile": (profile / n).tolist()}


def run_cell(args, device, config, heads, train, validation) -> dict:
    print(f"\n=== K={heads} ===", flush=True)
    seed_all(args.seed)
    model = build_mixture(config, device, heads, args.horizon)
    model.gradient_checkpointing = False
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    steps = min(args.passes * len(train), args.max_steps)
    interval = args.check_every or max(100, steps // 12)
    print(f"  {parameters:,} params, {len(train)} episodes, {steps} steps",
          flush=True)

    def schedule(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(args.warmup, 1)
        progress = (step - args.warmup) / max(steps - args.warmup, 1)
        return args.min_lr + (args.lr - args.min_lr) * 0.5 * (
            1 + math.cos(math.pi * min(progress, 1.0))
        )

    share = args.epsilon / max(heads - 1, 1)
    curve, start = [], time.time()
    for step in range(steps):
        rate = schedule(step)
        for group in optimizer.param_groups:
            group["lr"] = rate
        batch = train[step % len(train)]
        truth = exact_rotation(batch)
        valid = batch["target_mask"].any(2)
        optimizer.zero_grad(set_to_none=True)
        output = model(**model_feed(batch, 0))
        weight = valid.to(output.rotation.dtype)

        if heads == 1:
            loss = arm_loss(output.rotation, output.provisional_rotation,
                            truth, weight)
        else:
            stack = model.final_kabsch.stack
            # The winner is chosen WITHOUT gradient: selection is a discrete
            # decision, and backpropagating through it is a soft-min by another
            # name. Relaxed WTA keeps the losers alive at epsilon so a head that
            # starts badly is not abandoned forever.
            with torch.no_grad():
                error = rotation_geodesic(stack, truth[:, None]) * DEG
                winner = int(
                    ((error * valid[:, None]).sum(-1)).argmin(-1)[0]
                )
            loss = None
            for index in range(heads):
                scale = (1.0 - args.epsilon) if index == winner else share
                term = scale * arm_loss(
                    stack[:, index], output.provisional_rotation, truth, weight,
                )
                loss = term if loss is None else loss + term
        com = (
            (output.com - batch["target"].mean(2)).square().sum(-1) * weight
        ).sum() / weight.sum().clamp_min(1)
        (loss + 0.25 * com).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % interval == 0:
            value = mixture_metrics(model, validation, heads)
            value.update(step=step + 1,
                         elapsed_minutes=(time.time() - start) / 60.0)
            curve.append(value)
            print(f"    step {step+1:>5}  committed {value['committed']:6.2f}°  "
                  f"best-of-{heads} {value['best_of_k']:6.2f}°  "
                  f"spread {value['spread']:5.1f}°  "
                  f"[{value['elapsed_minutes']:5.1f}m]", flush=True)

    final = mixture_metrics(model, validation, heads)
    if heads == 1 and args.checkpoint:
        Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "heads": 1,
                    "horizon": args.horizon}, args.checkpoint)
        print(f"    saved K=1 checkpoint for the null control", flush=True)
    return {"heads": heads, "parameters": parameters, "steps": steps,
            "committed_degrees": final["committed"],
            "best_of_k_degrees": final["best_of_k"],
            "mode_spread_degrees": final["spread"],
            "per_head_degrees": final["profile"],
            "curve": curve,
            "elapsed_minutes": (time.time() - start) / 60.0}


@torch.no_grad()
def null_control(args, device, config, validation, magnitudes) -> list[dict]:
    """How much of best-of-K is order statistics rather than information?

    Takes the trained SINGLE-head model, perturbs its one pose K ways at a fixed
    magnitude, and takes the min -- tracing best-of-K against spread under the
    hypothesis that the heads carry diversity but no information. Without this, a
    falling best-of-K curve is ambiguous: min-over-K is a biased statistic, and the
    bias grows with spread, which itself grows with K.
    """
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_mixture(config, device, 1, args.horizon)
    model.load_state_dict(state["model"], strict=True)
    model.gradient_checkpointing = False
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    rows = []
    for magnitude in magnitudes:
        single = best = spread = 0.0
        count = 0
        for batch in validation:
            output = model(**model_feed(batch, 0))
            truth = exact_rotation(batch)
            valid = batch["target_mask"].any(2)
            divisor = valid.sum().clamp_min(1)
            single += float(
                (rotation_geodesic(output.rotation, truth) * DEG * valid).sum()
                / divisor
            )
            if magnitude <= 0:
                best += float(
                    (rotation_geodesic(output.rotation, truth) * DEG * valid
                     ).sum() / divisor
                )
                count += 1
                continue
            axis = torch.randn(args.null_heads, 3, generator=generator)
            axis = torch.nn.functional.normalize(axis, dim=-1)
            angle = math.radians(magnitude)
            turned = []
            for k in range(args.null_heads):
                a = axis[k].to(output.rotation.device, output.rotation.dtype)
                x, y, z = a
                cross = torch.stack([
                    torch.stack([torch.zeros_like(x), -z, y]),
                    torch.stack([z, torch.zeros_like(x), -x]),
                    torch.stack([-y, x, torch.zeros_like(x)]),
                ])
                eye = torch.eye(3, device=a.device, dtype=a.dtype)
                column = (math.cos(angle) * eye + math.sin(angle) * cross
                          + (1 - math.cos(angle)) * torch.outer(a, a))
                turned.append(output.rotation @ column.T)
            stack = torch.stack(turned, 1)                       # [B,K,T,3,3]
            error = rotation_geodesic(stack, truth[:, None]) * DEG
            best += float(error.min(1).values.mul(valid).sum() / divisor)
            pair = rotation_geodesic(stack[:, :, None], stack[:, None, :]) * DEG
            off = ~torch.eye(args.null_heads, dtype=torch.bool, device=pair.device)
            spread += float(
                (pair.permute(0, 3, 1, 2)[:, :, off] * valid[..., None]).sum()
                / divisor / max(args.null_heads * (args.null_heads - 1), 1)
            )
            count += 1
        n = max(count, 1)
        rows.append({"jitter_degrees": magnitude, "spread_degrees": spread / n,
                     "best_of_k_degrees": best / n,
                     "single_head_degrees": single / n})
        print(f"    jitter {magnitude:5.1f}°  spread {spread/n:6.2f}°  "
              f"best-of-{args.null_heads} {best/n:6.2f}°", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="where to save the K=1 model the null control needs")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--heads", default="1,5,8")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--validation-episodes", type=int, default=64)
    parser.add_argument("--predict-from", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--passes", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=6400)
    parser.add_argument("--check-every", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--null-heads", type=int, default=8)
    parser.add_argument("--null-magnitudes", default="0,10,20,30,45,60")
    parser.add_argument("--skip-null", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    seed_all(args.seed)

    train_pool = KubricObjects(args.root, "train", observed_frames=2,
                               predict_from=args.predict_from,
                               limit=args.episodes)
    validation_pool = KubricObjects(args.root, "validation", observed_frames=2,
                                    predict_from=args.predict_from,
                                    limit=args.validation_episodes)
    train = [collate(train_pool[i], device) for i in range(len(train_pool))]
    validation = [collate(validation_pool[i], device)
                  for i in range(len(validation_pool))]
    print(f"  {len(train)} train / {len(validation)} validation objects "
          f"({len(train_pool.assets)}/{len(validation_pool.assets)} assets, "
          f"asset-level split)", flush=True)

    report = {"probe": "k6_mixture_head", "seed": args.seed,
              "predict_from": args.predict_from, "horizon": args.horizon,
              "epsilon": args.epsilon, "cells": [], "null": [],
              "sealed_test_used": False}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    for heads in [int(h) for h in args.heads.split(",")]:
        report["cells"].append(
            run_cell(args, device, config, heads, train, validation)
        )
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    if not args.skip_null and args.checkpoint and Path(args.checkpoint).exists():
        print("\n=== matched-spread jitter null ===", flush=True)
        report["null"] = null_control(
            args, device, config, validation,
            [float(m) for m in args.null_magnitudes.split(",")],
        )
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n  {'K':>3} {'committed':>11} {'best-of-K':>11} {'spread':>9}")
    print(f"  {'-'*3} {'-'*11} {'-'*11} {'-'*9}")
    for cell in report["cells"]:
        print(f"  {cell['heads']:>3} {cell['committed_degrees']:>10.2f}° "
              f"{cell['best_of_k_degrees']:>10.2f}° "
              f"{cell['mode_spread_degrees']:>8.1f}°")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    cells = {c["heads"]: c for c in report["cells"]}
    if 1 not in cells or len(cells) < 2:
        print("    need K=1 plus at least one K>1 cell to say anything.")
        return
    base = cells[1]["committed_degrees"]
    top = max(k for k in cells if k > 1)
    gain = base - cells[top]["best_of_k_degrees"]
    collapsed = cells[top]["mode_spread_degrees"] < 1.0
    margin = None
    if report["null"]:
        spread = cells[top]["mode_spread_degrees"]
        nearest = min(report["null"],
                      key=lambda r: abs(r["spread_degrees"] - spread))
        margin = nearest["best_of_k_degrees"] - cells[top]["best_of_k_degrees"]
        print(f"    best-of-{top} {cells[top]['best_of_k_degrees']:.2f}° vs "
              f"K=1 committed {base:.2f}° ({gain:+.2f}°)")
        print(f"    null at spread {nearest['spread_degrees']:.1f}°: "
              f"{nearest['best_of_k_degrees']:.2f}° -> margin {margin:+.2f}°")
    if collapsed:
        print("\n    HEADS COLLAPSED (spread < 1°). Winner-take-all never ran and")
        print("    this result says NOTHING about multimodality. Fix the head init")
        print("    or epsilon and re-run before reading anything else.")
    elif margin is not None and margin > 3.0 and gain > 3.0:
        print("\n    MULTIMODALITY IS EXPLOITABLE ON KUBRIC. Best-of-K beats both the")
        print("    single head and a matched-spread null, so the K answers carry")
        print("    information rather than scatter. A conditional generative model")
        print("    has something to condition on -- diffusion is justified.")
    elif gain > 3.0:
        print("\n    BEST-OF-K FALLS BUT DOES NOT CLEAR THE NULL. That is the order-")
        print("    statistics artefact, not information: keeping the luckiest of K")
        print("    scattered guesses beats one guess having learned nothing.")
        print("    Diffusion would learn the marginal. Do not build it.")
    else:
        print("\n    NO GAIN FROM EXTRA ANSWERS. The conditional looks like the")
        print("    marginal, exactly as K1's flat 126-128° divergence implied. A")
        print("    diffusion model would sample random plausible rotations.")
        print("    Do not build it.")


if __name__ == "__main__":
    main()
