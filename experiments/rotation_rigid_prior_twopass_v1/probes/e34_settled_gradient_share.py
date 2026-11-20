#!/usr/bin/env python3
"""E34: what share of the training update did the settled-pose term actually carry?

WHY THIS EXISTS, AND WHY IT SHOULD HAVE RUN FIRST
Stage 2 reported a null: adding a differentiable settled-pose term changed the
unstable fraction by 1 point (59% -> 58%) and rotation error by +0.45 deg. But an
INERT term and a GENUINE null are indistinguishable from the outcome alone. T8 was
built with exactly this gate -- its heading term measured a gradient ratio of 2.133,
which is what made ITS null trustworthy -- and stage 2 then shipped without it. The
settled term was only checked in isolation (finite, norm 11.2), never as a fraction
of the update it was competing with.

So: at the state the model actually trained in, how large is the settled term's
gradient against the pose objective's, through the same parameters?

  ratio near 0      the term never reached the weights. The null says nothing about
                    the idea, only about the weight, and the retry is a calibrated
                    weight rather than abandoning the direction.
  ratio comparable  the term did push and the model still did not learn to emit
                    settled poses. That is a real negative result about the idea.

Measured on BOTH arms' final checkpoints. Arm A never saw the term, so its ratio is
what the weighting would have been had it been switched on -- a reference point for
whether arm B's training drifted the balance.

Averaged over episodes rather than taken from one batch: the per-episode ratio is
noisy, and a single batch is how a misleading number gets reported.

Sealed test is not involved.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from ..losses import two_pass_physical_loss
from .e15_mixture_head import build, to_device
from .settled_loss import settled_pose_loss


def norm_of(scalar, parameters) -> float:
    grads = torch.autograd.grad(scalar, parameters, retain_graph=True,
                                allow_unused=True)
    return math.sqrt(sum(float((g * g).sum()) for g in grads if g is not None))


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True,
                        help="label=path pairs, e.g. A=runs/.../resume_...pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--settled-weight", type=float, default=1.0,
                        help="the weight arm B trained with, so the reported share "
                             "is the one that actually applied")
    parser.add_argument("--settled-steps", type=int, default=120)
    parser.add_argument("--settled-softness", type=float, default=0.05)
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    pool = dataset(args.dataset, manifest, "validation", families=("rigid",),
                   seed=args.seed)
    stride = max(len(pool) // args.episodes, 1)
    indices = list(range(0, len(pool), stride))[:args.episodes]

    report = {"probe": "e34_settled_gradient_share",
              "settled_weight": args.settled_weight,
              "episodes": len(indices), "arms": {}, "sealed_test_used": False}

    for entry in args.checkpoints:
        label, path = entry.split("=", 1)
        seed_all(args.seed)
        state = torch.load(path, map_location=device, weights_only=False)
        model = build(config, device, int(state.get("heads", 1)),
                      config.model.blocks, "kabsch")
        model.load_state_dict(state["model"], strict=True)
        model.gradient_checkpointing = False
        model.train()
        parameters = [p for p in model.parameters() if p.requires_grad]

        base_norms, settled_norms, ratios = [], [], []
        for index in indices:
            batch = to_device(pool[index], device)
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            base = two_pass_physical_loss(output, batch, targets).total
            extra = args.settled_weight * settled_pose_loss(
                output, batch, targets,
                steps=args.settled_steps, softness=args.settled_softness,
            )
            if not float(extra):           # no resting frames in this episode
                continue
            b = norm_of(base, parameters)
            s = norm_of(extra, parameters)
            base_norms.append(b)
            settled_norms.append(s)
            ratios.append(s / max(b, 1e-12))
        if not ratios:
            print(f"  {label}: no episode had resting frames"); continue
        row = {
            "step": int(state.get("step", -1)),
            "trained_with_settled": float(state.get("settled_weight", 0.0)),
            "baseline_grad_mean": float(np.mean(base_norms)),
            "settled_grad_mean": float(np.mean(settled_norms)),
            "ratio_mean": float(np.mean(ratios)),
            "ratio_median": float(np.median(ratios)),
            "ratio_p10": float(np.percentile(ratios, 10)),
            "ratio_p90": float(np.percentile(ratios, 90)),
            "episodes_scored": len(ratios),
        }
        report["arms"][label] = row
        print(f"  {label}: step {row['step']}  trained_with_settled="
              f"{row['trained_with_settled']:g}  n={row['episodes_scored']}")
        print(f"    baseline grad {row['baseline_grad_mean']:.4f}   "
              f"settled grad {row['settled_grad_mean']:.4f}")
        print(f"    ratio  mean {row['ratio_mean']:.4f}  median "
              f"{row['ratio_median']:.4f}  [p10 {row['ratio_p10']:.4f}, "
              f"p90 {row['ratio_p90']:.4f}]", flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    for label, row in report["arms"].items():
        share = row["ratio_median"]
        if share < 0.01:
            note = "INERT -- the null says nothing about the idea, only the weight"
        elif share < 0.10:
            note = "weak -- a calibrated weight is the obvious retry"
        else:
            note = "comparable -- the term pushed, and the model still did not learn"
        print(f"    {label}: median share {share:.3f}  -> {note}")


if __name__ == "__main__":
    main()
