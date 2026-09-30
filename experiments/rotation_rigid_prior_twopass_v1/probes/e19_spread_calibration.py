#!/usr/bin/env python3
"""E19: does the flow know WHEN to be uncertain, even though it cannot know WHICH?

THE QUESTION, AND WHY IT IS THE ONE LEFT
Stage 5 produced three conclusions. Two of them -- that the discrete mixture beats
the flow head (30.34 vs 33.03), and that spread never converged toward E8's
18.6 deg -- rest on the frozen arms and are settled. The third, whether richer
conditioning would help, splits in two:

  which mode occurs   E16 settles this for ANY conditioning, not just the trunk's:
                      head choice sits at 0.96x chance between near-identical
                      observations, so no function of the observation predicts the
                      mode. Unfreezing cannot help at any learning rate.

  how much spread     NOT settled. Some launches are genuinely more uncertain than
                      others, and that much may well be readable from the
                      observation. This is what "calibrated distribution" was
                      supposed to mean, and it is the half worth measuring.

THE TEST
For each validation episode: the flow's predicted spread across its N samples,
against that episode's TRUE outcome uncertainty. The truth is taken the way E8
takes it -- from sibling episodes that share a UID and environment, whose observed
launch conditions are closest -- so "true uncertainty" means the same quantity in
both probes and the numbers sit on one scale.

  correlation present -> the model has learned when to be uncertain even though
      it cannot say which way. That is a real finding: a usable uncertainty
      estimate, and the first thing in this study a point model could not do.

  no correlation      -> the flow emits one fixed width regardless of the
      situation. Stage 5 is then a clean negative and should be written up as one.

Reports Spearman as well as Pearson: the relationship need only be monotone to be
useful, and outcome divergence is heavy-tailed.

No training. Runs on saved checkpoints in minutes. Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build
from .e18_flow_head import to_device, trunk_features
from .e8_outcome_divergence import describe
from .flow_head import FlowMatchingPoseHead, decode

DEG = 180.0 / torch.pi
# Siblings further apart than this in standardised observation space are not
# evidence about THIS episode's uncertainty -- they are a different launch.
NEIGHBOUR_LIMIT = 1.0


def rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    for position, index in enumerate(order):
        ranks[index] = float(position)
    return ranks


def correlate(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 3:
        return float("nan")
    mean_a, mean_b = sum(a) / n, sum(b) / n
    va = sum((x - mean_a) ** 2 for x in a)
    vb = sum((y - mean_b) ** 2 for y in b)
    if va <= 0 or vb <= 0:
        return float("nan")
    covariance = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    return covariance / (va ** 0.5 * vb ** 0.5)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "trunk-checkpoint",
                 "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--flow-steps", type=int, default=16)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--flow-blocks", type=int, default=4)
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    values = config.model

    seed_all(args.seed)
    trunk = build(config, device, 1, values.blocks, "kabsch")
    trunk.load_state_dict(torch.load(
        args.trunk_checkpoint, map_location=device, weights_only=False,
    )["model"], strict=True)
    trunk.gradient_checkpointing = False
    trunk.eval()

    head = FlowMatchingPoseHead(
        condition_dim=values.hidden_dim, width=args.width,
        blocks=args.flow_blocks, frames=values.frames,
    ).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    head.load_state_dict(state["head"], strict=True)
    head.eval()
    print(f"  head from step {state.get('step')}, {args.samples} samples", flush=True)

    # Pool train and validation, as E8 does: the neighbour test needs siblings,
    # and validation alone is sparse (~6 rollouts per UID per environment).
    records = []
    for split in ("train", "validation"):
        pool = dataset(args.dataset, manifest, split, families=("rigid",),
                       seed=args.seed)
        for index in range(len(pool)):
            record = describe(pool[index])
            record["index"], record["split"] = index, split
            records.append(record)
    print(f"  described {len(records)} episodes", flush=True)

    stacked = torch.stack([r["descriptor"] for r in records])
    scale = stacked.std(0).clamp_min(1e-6)
    for record in records:
        record["descriptor"] = record["descriptor"] / scale

    # True uncertainty for an episode: how differently its nearest siblings ended.
    groups = defaultdict(list)
    for record in records:
        groups[(record["uid"], record["environment"])].append(record)
    truth = {}
    for group in groups.values():
        for a, b in combinations(group, 2):
            distance = float(torch.linalg.vector_norm(
                a["descriptor"] - b["descriptor"]
            ))
            if distance > NEIGHBOUR_LIMIT:
                continue
            valid = a["valid"] & b["valid"]
            if not bool(valid.any()):
                continue
            divergence = float(
                (rotation_geodesic(a["rotation"], b["rotation"]) * DEG * valid
                 ).sum() / valid.sum().clamp_min(1)
            )
            for record in (a, b):
                key = (record["split"], record["index"])
                truth.setdefault(key, []).append(divergence)

    print(f"  {len(truth)} episodes have a near sibling "
          f"(observation gap <= {NEIGHBOUR_LIMIT})", flush=True)
    if len(truth) < 20:
        raise SystemExit("too few episodes with near siblings to correlate")

    validation_pool = dataset(args.dataset, manifest, "validation",
                              families=("rigid",), seed=args.seed)
    train_pool = dataset(args.dataset, manifest, "train",
                         families=("rigid",), seed=args.seed)
    pools = {"validation": validation_pool, "train": train_pool}

    generator = torch.Generator(device=device).manual_seed(args.seed)
    predicted, actual, tags = [], [], []
    with torch.no_grad():
        for (split, index), divergences in truth.items():
            batch = to_device(pools[split][index], device)
            targets, _ = targets_and_stages(batch)
            features, anchor_com, anchor_rotation = trunk_features(trunk, batch)
            _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
            token = head.sample(features, args.samples, args.flow_steps, generator)
            _, rotation = decode(token, anchor_com, radius, anchor_rotation)
            valid = targets.valid_rotation & batch["target_mask"].any(2)
            divisor = valid.sum().clamp_min(1)
            pairwise = rotation_geodesic(
                rotation[:, :, None], rotation[:, None, :],
            ) * DEG
            off = pairwise.sum((1, 2)) - torch.diagonal(
                pairwise, dim1=1, dim2=2,
            ).sum(-1)
            spread = float(
                (off * valid).sum()
                / (divisor * args.samples * (args.samples - 1))
            )
            predicted.append(spread)
            actual.append(sum(divergences) / len(divergences))
            tags.append(split)
            if len(predicted) % 100 == 0:
                print(f"    sampled {len(predicted)}", flush=True)

    pearson = correlate(predicted, actual)
    spearman = correlate(rank(predicted), rank(actual))
    held = [i for i, t in enumerate(tags) if t == "validation"]
    pearson_validation = correlate(
        [predicted[i] for i in held], [actual[i] for i in held],
    )
    spearman_validation = correlate(
        rank([predicted[i] for i in held]), rank([actual[i] for i in held]),
    )

    print(f"\n  episodes correlated      {len(predicted)}  "
          f"({len(held)} validation)")
    print(f"  predicted spread   mean {sum(predicted)/len(predicted):6.2f}  "
          f"sd {correlate(predicted, predicted) and (sum((x-sum(predicted)/len(predicted))**2 for x in predicted)/len(predicted))**0.5:6.2f}")
    print(f"  true divergence    mean {sum(actual)/len(actual):6.2f}  "
          f"sd {(sum((x-sum(actual)/len(actual))**2 for x in actual)/len(actual))**0.5:6.2f}")
    print(f"\n  Pearson  all {pearson:+.3f}   validation only {pearson_validation:+.3f}")
    print(f"  Spearman all {spearman:+.3f}   validation only {spearman_validation:+.3f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e19_spread_calibration",
        "question": "does predicted spread track true per-episode uncertainty?",
        "checkpoint": str(args.checkpoint),
        "samples": args.samples,
        "neighbour_limit": NEIGHBOUR_LIMIT,
        "episodes": len(predicted),
        "pearson": pearson, "spearman": spearman,
        "pearson_validation": pearson_validation,
        "spearman_validation": spearman_validation,
        "predicted_spread": predicted, "true_divergence": actual,
        "split": tags,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    if spearman != spearman:
        print("    not computable")
    elif spearman >= 0.3:
        print(f"    Spearman {spearman:+.3f}: predicted spread TRACKS true")
        print("    uncertainty. The flow has learned WHEN to be uncertain even")
        print("    though E16 shows it cannot learn WHICH way -- a usable")
        print("    uncertainty estimate, and the first thing here a point model")
        print("    could not produce.")
    elif spearman >= 0.15:
        print(f"    Spearman {spearman:+.3f}: weak but positive. Suggestive only;")
        print("    needs a second seed before it carries any weight.")
    else:
        print(f"    Spearman {spearman:+.3f}: predicted spread is essentially")
        print("    INDEPENDENT of true uncertainty. The flow emits one fixed")
        print("    width regardless of the situation, so it is not calibrated in")
        print("    any useful sense. Stage 5 is a clean negative -- write it up")
        print("    as one rather than quoting the min-over-N number.")


if __name__ == "__main__":
    main()
