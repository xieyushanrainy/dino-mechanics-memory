"""VERSION B of step 3: a mixture that PREDICTS ITS OWN SCALE.

Hypothesis: the mixture is anti-calibrated because it has no channel through which
to say "I am uncertain here", not because it cannot learn calibration. Give it one.

THE MEASUREMENT THAT MOTIVATES THIS, from last night. Both step-1 arms are
anti-calibrated -- they claim NARROWER spread where the outcome is LESS knowable --
and NLL training made it worse, not better:

  arm   Voronoi NLL @bw25   calibration, turn controlled
  wta         0.927                   -0.162
  nll         0.694 (better)          -0.246 (worse)

The reason is structural. The Voronoi kernel's bandwidth is a GLOBAL hyperparameter.
The model's only way to express uncertainty is to move hypotheses apart, and nothing
in the loss asks it to do that per episode -- so NLL improved WHERE the hypotheses
sit and not HOW WIDE the claim is. This version adds a per-episode predicted
log-bandwidth and trains the NLL through it, which makes the width a thing the model
is scored on rather than a constant someone chose.

WHAT IT DOES NOT ADDRESS. Plausibility and the path. This is a calibration fix; the
committed pose is expected to stay near the step-1 arms' 44 deg, worse than the
single head's 40.08. That is K6 section 8's point and not news.

WHY IT IS WORTH ITS OWN HOST ANYWAY. It is the cheapest of the three and the only
one aimed at a blocker found by measurement rather than by argument. If the
controlled correlation goes positive, "the model knows when it does not know"
becomes true for the first time in this project, which is a precondition for any
distributional deliverable.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from . import e63_prediction_io as io
from .e15_mixture_head import build, to_device

DEG = 180.0 / math.pi


class ScaleHead(nn.Module):
    """One scalar per episode: the log bandwidth of the density, in degrees.

    Initialised so the starting bandwidth is `base`, which keeps the first steps
    equivalent to the fixed-bandwidth arm and means any improvement is attributable
    to having the channel rather than to a different starting width.
    """

    def __init__(self, feature_dim: int, hidden: int = 128,
                 base: float = 20.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.constant_(self.body[-1].bias, math.log(base))

    def forward(self, feature):
        # clamped to a sane band: below ~2 deg the kernel is a spike that NLL can
        # exploit numerically, above ~90 it is wider than the whole problem
        return self.body(feature).squeeze(-1).clamp(math.log(2.0), math.log(90.0))


def nll_with_scale(hypotheses, truth, valid, log_scale_degrees):
    """E22's Voronoi estimator with the bandwidth supplied PER EPISODE.

    Note the `-3 log(scale)` term, which is what makes this a real density and not
    just a distance: widening the kernel to cover the truth costs normalisation, so
    the model cannot buy likelihood by claiming infinite uncertainty. That term is
    exactly why a predicted scale can be trained at all.
    """
    heads = hypotheses.shape[1]
    scale = (log_scale_degrees - math.log(DEG)).exp()
    distance = rotation_geodesic(hypotheses, truth[:, None])
    nearest = distance.amin(1)
    log_density = (-0.5 * (nearest / scale[:, None]) ** 2 - math.log(heads)
                   - 3 * log_scale_degrees[:, None] + 3 * math.log(DEG))
    weight = valid.to(hypotheses.dtype)
    return -(log_density * weight).sum() / weight.sum().clamp_min(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--trunk-checkpoint", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--heads", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=0,
                        help="0 = the complete train split (4137). Stage 1's "
                             "biggest win in this project, -10.55 deg, came from "
                             "noticing four fifths of the data was unused, and "
                             "selection was separately measured as data-limited "
                             "rather than unlearnable (top-1 48%% -> 54%% from 225 "
                             "to 1804 episodes, unsaturated). Do not shrink this "
                             "without a reason.")
    parser.add_argument("--max-steps", type=int, default=33000,
                        help="~8 passes over the full pool. Batch size is 1, so "
                             "steps ARE episode visits: 3200 steps over 4137 "
                             "episodes is three quarters of a single pass.")
    parser.add_argument("--cache", default="stream",
                        choices=("stream", "memory"),
                        help="stream loads each episode from disk per step. "
                             "memory is faster but caching the full pool needs "
                             "~27 GB (4137 x 6.68 MB), which is why e15 has the "
                             "same flag.")
    parser.add_argument("--check-every", type=int, default=400)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--base-bandwidth", type=float, default=20.0)
    parser.add_argument("--out", default="runs/plan_v3/step3_b_predictions.npz")
    parser.add_argument("--resume", default="auto", choices=("auto", "off"))
    parser.add_argument("--state", default="runs/plan_v3/step3_b_state.pt")
    parser.add_argument("--save-every", type=int, default=400)
    args = parser.parse_args()

    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    manifest = load_manifest(args.manifest)
    seed_all(42)
    model = build(config, device, args.heads, config.model.blocks, "kabsch")
    source = torch.load(args.trunk_checkpoint, map_location=device,
                        weights_only=False)["model"]
    own = model.state_dict()
    copied = {k: v for k, v in source.items()
              if k in own and own[k].shape == v.shape
              and not k.startswith("final_kabsch")}
    model.load_state_dict(copied, strict=False)
    head_ids = {id(p) for p in model.final_kabsch.parameters()}
    for parameter in model.parameters():
        if id(parameter) not in head_ids:
            parameter.requires_grad_(False)
    print(f"  trunk loaded: {len(copied)} tensors, frozen", flush=True)

    train_pool = dataset("new_datasets", manifest, "train",
                         families=("rigid",), seed=42)
    validation_pool = dataset("new_datasets", manifest, "validation",
                              families=("rigid",), seed=42)
    size = min(args.episodes, len(train_pool)) if args.episodes else len(train_pool)
    stride = len(train_pool) / size
    indices = [int(i * stride) for i in range(size)]
    cached = ([to_device(train_pool[i], device) for i in indices]
              if args.cache == "memory" else None)
    print(f"  {size} train episodes, {args.cache}"
          + (f" ({size * 6.68 / 1024:.1f} GB resident)" if cached else ""),
          flush=True)

    def episode_at(step):
        position = step % size
        return (cached[position] if cached
                else to_device(train_pool[indices[position]], device))

    probe = to_device(train_pool[0], device)
    with torch.no_grad():
        warm = model(**model_inputs(probe))
    feature_dim = warm.physical_hidden.shape[-1]
    scale_head = ScaleHead(feature_dim, base=args.base_bandwidth).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad] + \
                list(scale_head.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    print(f"  mixture head + scale head: "
          f"{sum(p.numel() for p in trainable):,} trainable\n", flush=True)

    start_step = 0
    if args.resume == "auto":
        state = io.load_state(args.state)
        compatible = (state is not None and state.get("heads") == args.heads
                      and state.get("episodes") == size)
        if state is not None and not compatible:
            print("  ignoring incompatible resume state", flush=True)
        elif compatible:
            model.load_state_dict(state["model"])
            scale_head.load_state_dict(state["scale_head"])
            optimizer.load_state_dict(state["optimizer"])
            start_step = int(state["step"])
            print(f"  RESUMED from step {start_step} of {args.max_steps}",
                  flush=True)

    def checkpoint(step):
        io.save_state(args.state, {
            "model": model.state_dict(), "scale_head": scale_head.state_dict(),
            "optimizer": optimizer.state_dict(), "step": step,
            "heads": args.heads, "episodes": size,
        })

    model.train()
    for step in range(start_step, args.max_steps):
        batch = episode_at(step)
        targets, _ = targets_and_stages(batch)
        valid = targets.valid_rotation & batch["target_mask"].any(2)
        output = model(**model_inputs(batch))
        stack = model.final_kabsch.stack
        pooled = output.physical_hidden[0][:, batch["input_mask"][0].bool()].mean((0, 1))
        log_scale = scale_head(pooled[None])
        loss = nll_with_scale(stack, targets.rotation, valid, log_scale)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if (step + 1) % args.check_every == 0:
            with torch.no_grad():
                spread = float((rotation_geodesic(
                    stack[:, :, None], stack[:, None, :]) * DEG).mean())
            print(f"    step {step + 1:>5}  nll {float(loss):8.3f}  "
                  f"scale {float(log_scale.exp()):6.2f} deg  "
                  f"head spread {spread:6.2f}", flush=True)
        if (step + 1) % args.save_every == 0:
            checkpoint(step + 1)

    checkpoint(args.max_steps)

    model.eval()
    scale_head.eval()
    records, scales = [], []
    with torch.no_grad():
        for position in range(len(validation_pool)):
            sample = validation_pool[position]
            batch = to_device(sample, device)
            targets, _ = targets_and_stages(batch)
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            output = model(**model_inputs(batch))
            stack = model.final_kabsch.stack[0]
            pooled = output.physical_hidden[0][
                :, batch["input_mask"][0].bool()].mean((0, 1))
            scale = float(scale_head(pooled[None]).exp())
            scales.append(scale)
            records.append({
                "uid": sample["uid"], "rollout": sample["episode_id"],
                "environment": sample["environment"],
                "rotation": output.rotation[0].cpu(),
                "hypotheses": stack.cpu(), "com": output.com[0].cpu(),
                "scale": np.array([scale], dtype=np.float32),
                "valid": valid.cpu(),
            })
            if (position + 1) % 50 == 0:
                print(f"    predict {position + 1}/{len(validation_pool)}",
                      flush=True)

    scales = np.array(scales)
    print(f"\n  predicted scale: mean {scales.mean():.2f} deg, "
          f"sd {scales.std():.2f}, range {scales.min():.2f}-{scales.max():.2f}")
    if scales.std() < 0.5:
        print(f"  WARNING: the predicted scale is nearly constant, so this version "
              f"did not\n           use the channel it was built to have. "
              f"e63 will report calibration as\n           unmeasurable rather "
              f"than as a result.")

    io.save(args.out, records, {
        "version": "B_scale_head",
        "hypothesis": "a per-episode predicted bandwidth makes calibration "
                      "trainable",
        "addresses": ["anti-calibration, measured at -0.246"],
        "does_not_address": ["plausibility", "the path"],
        "heads": args.heads, "steps": args.max_steps,
        "scale_mean": float(scales.mean()), "scale_sd": float(scales.std()),
    })


if __name__ == "__main__":
    main()
