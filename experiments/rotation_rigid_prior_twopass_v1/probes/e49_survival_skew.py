"""E49: E48's survival ranking was a norm-skew artefact, and the fix for it.

E48 ranked candidate loss terms by gradient SURVIVAL, ||mean g|| / mean ||g||,
on the grounds that survival is what decides whether a minibatch cancels. That
much is right. Using it to RANK terms is not, because survival is not scale
invariant: if one episode's gradient is far larger than the rest, the mean
gradient is essentially that episode and survival rises toward 1 with no
agreement between episodes at all.

This probe scores the same gradients two ways. `raw` is E48's measure. `unit`
normalises each episode's gradient to unit length first, which asks only whether
the DIRECTIONS agree -- the question shared weights actually care about. Where
the two disagree, the norms explain it, so the norm distribution is reported
alongside rather than summarised to a mean.

Measured on the arm-A trunk: the magnitude term scored 2.94x chance raw against
the main loss's 1.73x, but 1.17x against 1.63x once normalised. It was never the
better-conditioned signal; one episode in twenty was carrying 27.8% of its total
gradient norm.

The second half of the probe is the consequence. `turn_surrogate` is 2(1-cos t),
so squaring its difference is roughly QUARTIC in the angle error, which is where
the skew comes from. `--forms squared,huber` compares that against the house
convention every term of `two_pass_physical_loss` already follows -- normalise to
O(1), then smooth-L1 -- and reports the weight at which each form carries a given
share of the main loss's gradient, which is what a training arm needs to know.

Read `WEIGHT so the term carries ~0.4x` as a share of the step DIRECTION, not a
step size: the trainer clips the total gradient to norm 1.0 at every step.
"""
from __future__ import annotations

import argparse
import json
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
from .settled_loss import magnitude_loss


def flat(gradients, parameters):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for g, p in zip(gradients, parameters)]).detach()


def survival(stack, unit: bool):
    """||mean g|| / mean ||g||, optionally after normalising each episode.

    `unit=False` is E48's measure and is confounded by norm skew; `unit=True` is
    the scale-invariant version. Both are compared against 1/sqrt(n), the value
    independent random directions would give.
    """
    if unit:
        stack = [g / g.norm().clamp_min(1e-12) for g in stack]
        scale = torch.ones(())
    else:
        scale = torch.stack([g.norm() for g in stack]).mean()
    return float(torch.stack(stack).mean(0).norm() / scale.clamp_min(1e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--checkpoint", default="runs/plan_v3/seed_armA.pt",
                        help="the arm-A trunk, which is also the shared "
                             "initialisation of the paired training arms")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--forms", default="squared,huber")
    parser.add_argument("--share", type=float, default=0.4,
                        help="share of the main loss's gradient to calibrate a "
                             "weight for")
    parser.add_argument("--out", default="runs/plan_v3/e49_survival_skew.json")
    args = parser.parse_args()

    forms = [f for f in args.forms.split(",") if f]
    device = torch.device("cpu")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    pool = dataset("new_datasets", load_manifest(args.manifest), "validation",
                   families=("rigid",), seed=42)
    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                     weights_only=False)["model"], strict=True)
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]

    signals = ["main"] + forms
    collected = {name: [] for name in signals}
    ratios = {form: [] for form in forms}
    stride = max(len(pool) // args.episodes, 1)
    for index in range(0, len(pool), stride):
        if len(collected["main"]) >= args.episodes:
            break
        batch = to_device(pool[index], device)
        targets, _ = targets_and_stages(batch)
        output = model(**model_inputs(batch))
        valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
        terms = {"main": two_pass_physical_loss(output, batch, targets).total}
        for form in forms:
            terms[form] = magnitude_loss(output, targets, valid, form)
        for name, value in terms.items():
            gradient = torch.autograd.grad(value, parameters, retain_graph=True,
                                           allow_unused=True)
            collected[name].append(flat(gradient, parameters))
        main_norm = float(collected["main"][-1].norm())
        for form in forms:
            ratios[form].append(float(collected[form][-1].norm()) / main_norm)
        print(f"    episode {len(collected['main'])}/{args.episodes}", flush=True)

    count = len(collected["main"])
    chance = 1.0 / np.sqrt(count)
    print(f"\n  SURVIVAL, scored raw (E48's measure) and per-episode unit-normalised")
    print(f"  random-direction baseline at n={count} is {chance:.3f}\n")
    print(f"  {'signal':<10}{'raw':>8}{'xchance':>9}{'unit':>8}{'xchance':>9}"
          f"{'med|g|':>9}{'max|g|':>10}{'max/med':>9}{'top1':>7}")
    summary = {}
    for name in signals:
        stack = collected[name]
        norms = torch.stack([g.norm() for g in stack])
        raw, uni = survival(stack, False), survival(stack, True)
        summary[name] = {
            "survival_raw": raw, "survival_unit": uni, "random_baseline": chance,
            "ratio_raw": raw / chance, "ratio_unit": uni / chance,
            "norm_median": float(norms.median()), "norm_max": float(norms.max()),
            "norm_min": float(norms.min()),
            "norm_max_over_median": float(norms.max() / norms.median().clamp_min(1e-12)),
            "top1_share_of_sum": float(norms.max() / norms.sum()),
            "episodes": count,
        }
        row = summary[name]
        print(f"  {name:<10}{raw:8.3f}{raw / chance:9.2f}{uni:8.3f}"
              f"{uni / chance:9.2f}{row['norm_median']:9.3f}{row['norm_max']:10.3f}"
              f"{row['norm_max_over_median']:9.1f}{row['top1_share_of_sum']:7.1%}")

    print(f"\n  Where raw and unit disagree, read the max/med and top1 columns: a")
    print(f"  single dominant episode raises raw survival and nothing else.")

    print(f"\n  CONDITIONING of each form, as a ratio to the main loss's gradient")
    print(f"  on the SAME episode (so a weight can be read off it)\n")
    print(f"  {'form':<10}{'median':>9}{'min':>9}{'max':>9}{'max/med':>9}"
          f"{f'w@{args.share:g}x':>9}")
    for form in forms:
        series = np.array(ratios[form])
        median = float(np.median(series))
        weight = args.share / max(median, 1e-12)
        summary[form].update({
            "ratio_to_main_median": median,
            "ratio_to_main_min": float(series.min()),
            "ratio_to_main_max": float(series.max()),
            "ratio_to_main_max_over_median": float(series.max() / max(median, 1e-12)),
            "weight_for_share": weight, "share": args.share,
        })
        print(f"  {form:<10}{median:9.4f}{series.min():9.4f}{series.max():9.4f}"
              f"{series.max() / max(median, 1e-12):9.1f}{weight:9.1f}")

    print(f"\n  The max column is the one that matters: it is the worst episode's")
    print(f"  pull relative to the main loss, and this trainer takes ONE episode")
    print(f"  per step. A weight sets the term's share of the step DIRECTION --")
    print(f"  the total gradient is clipped to norm 1.0 regardless.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
