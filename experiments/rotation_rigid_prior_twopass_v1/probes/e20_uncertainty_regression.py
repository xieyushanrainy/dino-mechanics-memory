#!/usr/bin/env python3
"""E20: is outcome uncertainty predictable from the observation AT ALL?

WHY THIS AND NOT MORE FLOW TUNING
E19 found the flow's predicted spread essentially independent of true uncertainty
(Spearman +0.06): it emits ~25 deg whether the situation is nearly determined or
completely open. Two explanations fit, and they lead opposite ways:

  the objective failed   the information is in the observation, but a plain
                         flow-matching loss never had to use it. Each episode is
                         seen once with one outcome, so the model can learn the
                         MARGINAL spread -- 25 deg, about the dataset average --
                         and never the conditional one. Only 464 of 1792 episodes
                         have even one near sibling, so that signal is thin.

  it is not there        uncertainty simply is not a function of two observed
                         frames. Then E19's result was inevitable, not a defect.

This asks the question directly: train a small head on the trunk's features to
REGRESS each episode's uncertainty, supervised. No generative machinery, nothing
to discover as a side effect -- if the information is present and usable, this is
the most favourable test it can get.

HOW UNCERTAINTY IS DEFINED
Exactly as E8 and E19 define it: how differently sibling episodes ended, where
siblings share a UID and environment and were launched closest in standardised
observation space. Same quantity throughout, so the numbers stay on one scale.

READING IT
Reported on a held-out split, against two baselines that matter:

  predict the mean   what you score by ignoring the observation entirely. The
                     head must beat this or it has learned nothing.
  Spearman           does it rank situations by risk? That is what a usable
                     confidence signal needs, and it is what E19 measured at
                     +0.06 for the flow.

  clearly positive -> uncertainty IS predictable. Stage 5's failure was its
      objective, and a supervised confidence estimate is a deliverable a point
      model cannot provide: "this drop is unpredictable, do not trust it".
  near zero        -> uncertainty is NOT predictable from two frames. E19's
      calibration failure was unavoidable, the negative result is much stronger,
      and the frozen-features question is closed -- a direct supervised probe is
      the best case those features will ever get.

Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch
from torch import nn

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build
from .e18_flow_head import to_device, trunk_features
from .e19_spread_calibration import NEIGHBOUR_LIMIT, correlate, rank
from .e8_outcome_divergence import describe

DEG = 180.0 / torch.pi


class UncertaintyHead(nn.Module):
    """Pools the trunk's per-frame features and predicts one number: how
    uncertain this episode's outcome is, in degrees.

    Deliberately small. The question is whether the INFORMATION exists, not
    whether a large model can memorise 400 training targets -- and with a few
    hundred examples a big head would answer the wrong question convincingly.
    """

    def __init__(self, condition_dim: int = 128, width: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(condition_dim), nn.Linear(condition_dim, width),
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1),
        )

    def forward(self, features):
        """features [B, condition_dim] -> predicted uncertainty [B]."""
        return self.body(features).squeeze(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "trunk-checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--holdout", type=float, default=0.3,
                        help="fraction of episodes held out for the report")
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

    records = []
    pools = {}
    for split in ("train", "validation"):
        pool = dataset(args.dataset, manifest, split, families=("rigid",),
                       seed=args.seed)
        pools[split] = pool
        for index in range(len(pool)):
            record = describe(pool[index])
            record["index"], record["split"] = index, split
            records.append(record)
    print(f"  described {len(records)} episodes", flush=True)

    stacked = torch.stack([r["descriptor"] for r in records])
    scale = stacked.std(0).clamp_min(1e-6)
    for record in records:
        record["descriptor"] = record["descriptor"] / scale

    groups = defaultdict(list)
    for record in records:
        groups[(record["uid"], record["environment"])].append(record)
    truth = defaultdict(list)
    for group in groups.values():
        for a, b in combinations(group, 2):
            if float(torch.linalg.vector_norm(
                a["descriptor"] - b["descriptor"]
            )) > NEIGHBOUR_LIMIT:
                continue
            valid = a["valid"] & b["valid"]
            if not bool(valid.any()):
                continue
            divergence = float(
                (rotation_geodesic(a["rotation"], b["rotation"]) * DEG * valid
                 ).sum() / valid.sum().clamp_min(1)
            )
            truth[(a["split"], a["index"])].append(divergence)
            truth[(b["split"], b["index"])].append(divergence)
    keys = sorted(truth)
    print(f"  {len(keys)} episodes have a near sibling", flush=True)
    if len(keys) < 60:
        raise SystemExit("too few labelled episodes to train and hold out")

    # Trunk features once; the trunk is frozen so they never change.
    print("  extracting features ...", flush=True)
    inputs, labels = [], []
    with torch.no_grad():
        for split, index in keys:
            batch = to_device(pools[split][index], device)
            features, _, _ = trunk_features(trunk, batch)
            mask = batch["target_mask"].any(2)[..., None].to(features.dtype)
            inputs.append((features * mask).sum(1) / mask.sum(1).clamp_min(1))
            labels.append(sum(truth[(split, index)]) / len(truth[(split, index)]))
    inputs = torch.cat(inputs, 0)
    labels = torch.tensor(labels, device=device, dtype=inputs.dtype)

    # Split by OBJECT, not by episode: sibling episodes share a uid and their
    # labels are computed from each other, so an episode-wise split would leak
    # the answer across the boundary and inflate the result.
    uids = sorted({r["uid"] for r in records})
    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(uids), generator=generator).tolist()
    held_uids = {uids[i] for i in order[: max(1, int(len(uids) * args.holdout))]}
    lookup = {(r["split"], r["index"]): r["uid"] for r in records}
    held = torch.tensor(
        [lookup[k] in held_uids for k in keys], device=device,
    )
    print(f"  {int((~held).sum())} train / {int(held.sum())} held-out episodes, "
          f"split by object", flush=True)

    mean = labels[~held].mean()
    standard = labels[~held].std().clamp_min(1e-6)
    head = UncertaintyHead(values.hidden_dim, args.width).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr,
                                  weight_decay=1e-2)
    target = (labels - mean) / standard
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction = head(inputs[~held])
        loss = (prediction - target[~held]).square().mean()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 100 == 0:
            with torch.no_grad():
                validation = (
                    head(inputs[held]) - target[held]
                ).square().mean()
            print(f"    epoch {epoch + 1:>4}  train {float(loss):.4f}  "
                  f"held-out {float(validation):.4f}", flush=True)

    with torch.no_grad():
        predicted = head(inputs[held]) * standard + mean
    actual = labels[held]
    predicted_list = [float(x) for x in predicted]
    actual_list = [float(x) for x in actual]

    # The baseline that matters: ignore the observation, always say the mean.
    baseline_error = float((actual - mean).abs().mean())
    head_error = float((predicted - actual).abs().mean())
    pearson = correlate(predicted_list, actual_list)
    spearman = correlate(rank(predicted_list), rank(actual_list))

    print(f"\n  held-out episodes           {len(actual_list)}")
    print(f"  true uncertainty       mean {float(actual.mean()):6.2f}  "
          f"sd {float(actual.std()):6.2f}")
    print(f"  predicted              mean {float(predicted.mean()):6.2f}  "
          f"sd {float(predicted.std()):6.2f}")
    print(f"\n  mean absolute error, always-predict-the-mean  {baseline_error:6.2f} deg")
    print(f"  mean absolute error, learned head             {head_error:6.2f} deg")
    print(f"  Pearson {pearson:+.3f}   Spearman {spearman:+.3f}")
    print(f"  (E19: the flow's own spread scored Spearman +0.057)")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e20_uncertainty_regression",
        "question": "is outcome uncertainty predictable from the observation?",
        "labelled_episodes": len(keys),
        "held_out": len(actual_list),
        "split_by": "object",
        "baseline_mean_absolute_error": baseline_error,
        "head_mean_absolute_error": head_error,
        "pearson": pearson, "spearman": spearman,
        "flow_spearman_e19": 0.057,
        "predicted": predicted_list, "actual": actual_list,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    beats = head_error < baseline_error - 0.5
    if spearman >= 0.3 and beats:
        print(f"    Uncertainty IS predictable (Spearman {spearman:+.3f}, and it")
        print(f"    beats always-predict-the-mean by {baseline_error - head_error:.2f} deg).")
        print("    So Stage 5's flat spread was its OBJECTIVE, not the data, and a")
        print("    supervised confidence estimate is a real deliverable: it can")
        print("    say which drops not to trust. A point model cannot.")
    elif spearman >= 0.15 or beats:
        print(f"    Weak signal (Spearman {spearman:+.3f}, "
              f"{baseline_error - head_error:+.2f} deg vs the mean baseline).")
        print("    Suggestive at best; needs a second seed before it carries weight.")
    else:
        print(f"    Uncertainty is NOT predictable from two frames "
              f"(Spearman {spearman:+.3f},")
        print(f"    {baseline_error - head_error:+.2f} deg against simply predicting the mean).")
        print("    E19's flat spread was therefore UNAVOIDABLE, not a defect of the")
        print("    flow, and the frozen-features question is closed: a direct")
        print("    supervised probe is the best case those features will ever get.")


if __name__ == "__main__":
    main()
