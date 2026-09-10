#!/usr/bin/env python3
"""E16: are the K heads covering OUTCOMES, or partitioning INPUTS?

WHY THIS DECIDES THE NEXT BUILD
E15 showed a 5-head winner-take-all model beats a single head by 10.15 deg, and
that the gain clears a matched-spread jitter null by 19.88 deg, so the diversity
is learned rather than lucky. What E15 cannot say is WHY a single head was
losing, and the two candidates need different fixes:

  (a) OUTCOME MULTIMODALITY. The same observation genuinely admits several
      endings -- the object can topple either way -- so any point estimate must
      average them. Fix: a generative head you sample from (R2b).

  (b) INPUT PARTITIONING. The outcome is determined by the observation, but
      different regions of input space need different behaviour and one head
      cannot cover them all. Fix: better conditioning or routing. A diffusion
      model would be the wrong tool and an expensive mistake.

THE TEST
Take pairs of episodes that share a UID and an environment -- same object, same
scene, only the launch condition differs -- exactly as E8 paired them, and using
E8's observation descriptor so the two probes are directly comparable. For each
pair ask whether the two episodes select the SAME winning head, and bin by how
similar the two observations are.

  disagreement ~ CHANCE even for the most similar pairs
      -> head choice is not a function of the input. The heads are covering
         different endings of the same beginning. That is (a).

  disagreement ~ 0 for the most similar pairs, rising with distance
      -> head choice is determined by the input. The heads have carved up input
         space. That is (b).

CHANCE IS THE BASELINE, NOT ZERO. With heads used at frequencies p_k, two
unrelated episodes already disagree with probability 1 - sum(p_k^2). For five
evenly used heads that is 0.80, so an 80% disagreement rate among near-identical
pairs means head choice carries NO input information -- it is not a weak result,
it is the (a) result. The chance rate is computed from the observed head usage
and printed alongside every bin.

Validation episodes by default: these were never trained on, so the head
assignment reflects what the model generalises rather than what it memorised.

Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, per_head_error, to_device
from .e8_outcome_divergence import DISTANCE_BINS, describe

DEG = 180.0 / torch.pi


def bin_label(distance: float) -> str:
    return next(
        f"{low}-{high}" for low, high in zip(DISTANCE_BINS, DISTANCE_BINS[1:])
        if low <= distance < high
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="validation",
                        choices=("validation", "train", "both"))
    parser.add_argument("--max-episodes", type=int, default=0,
                        help="0 uses the whole split")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))

    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    heads = int(state.get("heads", 0))
    if heads < 2:
        raise SystemExit(
            f"--checkpoint must be a MIXTURE checkpoint; this one has {heads} "
            f"head(s). There is no head assignment to analyse."
        )
    seed_all(args.seed)
    model = build(config, device, heads, config.model.blocks)
    model.load_state_dict(state["model"])
    model.gradient_checkpointing = False
    model.eval()
    print(f"  loaded K={heads} checkpoint from step {state.get('step')}",
          flush=True)

    splits = ("train", "validation") if args.split == "both" else (args.split,)
    records = []
    with torch.no_grad():
        for split in splits:
            episodes = dataset(args.dataset, manifest, split,
                               families=("rigid",), seed=args.seed)
            print(f"  scoring {split} ({len(episodes)} episodes)", flush=True)
            for sample in episodes:
                if args.max_episodes and len(records) >= args.max_episodes:
                    break
                record = describe(sample)          # E8's observation descriptor
                batch = to_device(sample, device)
                targets, _ = targets_and_stages(batch)
                model(**model_inputs(batch))
                errors = per_head_error(
                    model.final_kabsch.stack, targets, batch,
                )
                record["winner"] = int(errors.argmin())
                record["best_degrees"] = float(errors.min()) * DEG
                record["split"] = split
                records.append(record)
                if len(records) % 50 == 0:
                    print(f"    scored {len(records)}", flush=True)
    if len(records) < 2:
        raise SystemExit("need at least two episodes")

    # E8's standardisation, so a "distance" here means what it means there.
    stacked = torch.stack([r["descriptor"] for r in records])
    scale = stacked.std(0).clamp_min(1e-6)
    for record in records:
        record["descriptor"] = record["descriptor"] / scale

    usage = Counter(r["winner"] for r in records)
    total = sum(usage.values())
    frequencies = {k: usage.get(k, 0) / total for k in range(heads)}
    chance = 1.0 - sum(p * p for p in frequencies.values())
    print(f"\n  head usage over {total} episodes:")
    for k in range(heads):
        share = frequencies[k]
        print(f"    head {k}: {usage.get(k, 0):>4}  ({share:>5.1%})"
              f"  {'#' * int(round(share * 50))}")
    print(f"  chance disagreement between two unrelated episodes: {chance:.3f}")
    if max(frequencies.values()) > 0.9:
        print("  WARNING: one head takes >90% of episodes. The mixture is nearly"
              " a single head and this analysis is weak.")

    groups = defaultdict(list)
    for record in records:
        groups[(record["uid"], record["environment"], record["split"])].append(record)

    bins = defaultdict(lambda: {"pairs": 0, "different": 0, "divergence": []})
    for group in groups.values():
        for a, b in combinations(group, 2):
            distance = float(
                torch.linalg.vector_norm(a["descriptor"] - b["descriptor"])
            )
            valid = a["valid"] & b["valid"]
            if not bool(valid.any()):
                continue
            label = bin_label(distance)
            entry = bins[label]
            entry["pairs"] += 1
            entry["different"] += int(a["winner"] != b["winner"])
            # E8's own quantity, recomputed here so the two columns sit side by
            # side: how differently the two episodes actually ended.
            divergence = rotation_geodesic(a["rotation"], b["rotation"]) * DEG
            entry["divergence"].append(
                float((divergence * valid).sum() / valid.sum().clamp_min(1))
            )

    ordered = [
        f"{low}-{high}" for low, high in zip(DISTANCE_BINS, DISTANCE_BINS[1:])
        if f"{low}-{high}" in bins
    ]
    print(f"\n  {'observation gap':>16}  {'pairs':>6}  {'diff head':>10}  "
          f"{'vs chance':>10}  {'outcome gap':>12}")
    print(f"  {'-'*16}  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*12}")
    curve = []
    for label in ordered:
        entry = bins[label]
        rate = entry["different"] / max(entry["pairs"], 1)
        divergence = sum(entry["divergence"]) / max(len(entry["divergence"]), 1)
        curve.append({
            "observation_bin": label,
            "pairs": entry["pairs"],
            "different_head_rate": rate,
            "chance_rate": chance,
            "ratio_to_chance": rate / chance if chance > 0 else float("nan"),
            "outcome_divergence_degrees": divergence,
        })
        print(f"  {label:>16}  {entry['pairs']:>6}  {rate:>10.3f}  "
              f"{rate / chance if chance else float('nan'):>10.2f}x  "
              f"{divergence:>11.1f} deg")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e16_head_assignment",
        "question": "do the heads cover outcomes (multimodal) or partition "
                    "inputs (routing)?",
        "checkpoint": str(args.checkpoint),
        "heads": heads,
        "split": args.split,
        "episodes": total,
        "head_usage": {str(k): usage.get(k, 0) for k in range(heads)},
        "chance_disagreement": chance,
        "curve": curve,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    # The verdict rests on the closest bin: that is where the observations are
    # most nearly identical and the two explanations diverge most sharply.
    closest = next((c for c in curve if c["pairs"] >= 10), None)
    print("\n  VERDICT")
    if closest is None:
        print("    Too few pairs in any bin to call. Try --split both.")
        return
    ratio = closest["ratio_to_chance"]
    print(f"    Nearest usable bin: observation gap {closest['observation_bin']}, "
          f"{closest['pairs']} pairs")
    if ratio >= 0.8:
        print(f"    Head choice is at {ratio:.2f}x chance among the most similar")
        print("    observations -- i.e. essentially independent of the input.")
        print("    (a) OUTCOME MULTIMODALITY. The heads cover different endings of")
        print("    the same beginning. A generative head (R2b) is the right build.")
    elif ratio <= 0.4:
        print(f"    Head choice is at {ratio:.2f}x chance among the most similar")
        print("    observations -- i.e. largely determined by the input.")
        print("    (b) INPUT PARTITIONING. The heads carved up input space. Fix the")
        print("    conditioning; do NOT build a diffusion head on this evidence.")
    else:
        print(f"    Head choice is at {ratio:.2f}x chance among the most similar")
        print("    observations -- between the two readings. Both effects are")
        print("    likely present. Widen the evidence (--split both, the K=8 lab")
        print("    arm) before committing to R2b.")


if __name__ == "__main__":
    main()
