#!/usr/bin/env python3
"""The null control E15 needs: what does best-of-K buy from pure noise?

WHY THIS IS NECESSARY
min-over-K is a biased statistic. Take K guesses scattered around a mean, keep
whichever landed closest to the target, and you beat a single guess EVEN WHEN
NOTHING WAS LEARNED -- that is order statistics, not modelling. The bias grows
with the spread of the guesses, so a mixture that merely learned to be diffuse
will post a flattering best-of-K and look like a confirmation of mean collapse.

E15's first two checkpoints show exactly that coupling:

    step 208   spread 36.54   best-of-K 41.80
    step 416   spread 20.68   best-of-K 45.04

Best-of-K tracked the spread down rather than continuing to improve, which is
what an artefact does and what learned modes should not do.

WHAT THIS MEASURES
The null curve. Take the trained SINGLE-head model, perturb its one rotation K
ways with random rotations of a fixed magnitude, and take the min. Sweeping the
magnitude traces best-of-K as a function of spread under the null hypothesis
that the heads carry no information -- only diversity.

HOW TO READ IT
Plot the mixture's (spread, best-of-K) point against this curve.

    on or above the curve -> the mixture bought nothing that random jitter of
                             the same width would not have bought. E15 is an
                             artefact and does NOT support mean collapse.
    clearly below         -> the heads are pointed at something. The diversity
                             is structured, and mean collapse is supported.

The same seed and the same 64 validation episodes as the main probe, so the
numbers are directly comparable.

Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import axis_angle_rotation
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device

DEG = 180.0 / torch.pi


def random_rotations(shape, degrees: float, device, dtype, generator):
    """K random rotations of fixed angle about uniformly random axes."""
    axis = torch.randn(*shape, 3, device=device, dtype=dtype, generator=generator)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return axis_angle_rotation(axis * (degrees / DEG))


@torch.no_grad()
def null_point(model, batches, targets_cache, heads, degrees, generator):
    """Best-of-K and realised spread when the K poses are jitter, not modes."""
    model.eval()
    best = spread = 0.0
    for batch, targets in zip(batches, targets_cache):
        output = model(**model_inputs(batch))
        base = output.rotation                          # [B,T,3,3]
        valid = targets.valid_rotation & batch["target_mask"].any(2)
        divisor = valid.sum().clamp_min(1)
        # [B,K,T,3,3]: the same pose, nudged K independent ways.
        jitter = random_rotations(
            (base.shape[0], heads, base.shape[1]),
            degrees, base.device, base.dtype, generator,
        )
        stack = base[:, None] @ jitter
        error = rotation_geodesic(stack, targets.rotation[:, None])
        per_head = (error * valid[:, None]).sum((0, 2)) / valid[:, None].sum((0, 2)).clamp_min(1)
        best += float(per_head.min()) * DEG
        pairwise = rotation_geodesic(stack[:, :, None], stack[:, None, :]) * DEG
        off_diagonal = pairwise.sum((1, 2)) - torch.diagonal(
            pairwise, dim1=1, dim2=2,
        ).sum(-1)
        spread += float(
            (off_diagonal * valid).sum() / (divisor * heads * (heads - 1))
        )
    count = max(len(batches), 1)
    return best / count, spread / count


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--heads", type=int, default=5,
                        help="must match the mixture arm being controlled for")
    parser.add_argument("--validation-episodes", type=int, default=64)
    parser.add_argument("--degrees", default="0,5,10,15,20,25,30,35,40,50",
                        help="jitter magnitudes to sweep")
    parser.add_argument("--repeats", type=int, default=3,
                        help="draws per magnitude, averaged")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))

    # Same pool, same seed, same subset rule as e15_mixture_head.
    validation_pool = dataset(args.dataset, manifest, "validation",
                              families=("rigid",), seed=args.seed)

    def subset(pool, count):
        total = len(pool)
        if count >= total:
            return [pool[i] for i in range(total)]
        stride = total / count
        return [pool[int(i * stride)] for i in range(count)]

    batches, targets_cache = [], []
    for sample in subset(validation_pool, args.validation_episodes):
        batch = to_device(sample, device)
        batches.append(batch)
        targets_cache.append(targets_and_stages(batch)[0])

    seed_all(args.seed)
    model = build(config, device, 1, config.model.blocks)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if int(state.get("heads", 1)) != 1:
        raise SystemExit(
            f"--checkpoint must be the SINGLE-head control; this one has "
            f"{state['heads']} heads. The null curve is what jitter buys on top "
            f"of the baseline pose."
        )
    model.load_state_dict(state["model"])
    model.gradient_checkpointing = False

    generator = torch.Generator(device=device).manual_seed(args.seed)
    single, _ = null_point(model, batches, targets_cache, 1, 0.0, generator)
    print(f"\n  single-head validation error: {single:.2f} deg")
    print(f"  null curve for best-of-{args.heads} at matched spread\n")
    print(f"  {'jitter':>7}  {'spread':>7}  {'best-of-K':>9}  {'gain':>7}")
    print(f"  {'-'*7}  {'-'*7}  {'-'*9}  {'-'*7}")

    curve = []
    for degrees in [float(x) for x in args.degrees.split(",") if x]:
        best = spread = 0.0
        for _ in range(args.repeats):
            b, s = null_point(
                model, batches, targets_cache, args.heads, degrees, generator,
            )
            best += b / args.repeats
            spread += s / args.repeats
        curve.append({
            "jitter_degrees": degrees,
            "spread_degrees": spread,
            "best_of_k_degrees": best,
            "gain_over_single": single - best,
        })
        print(f"  {degrees:>7.1f}  {spread:>7.2f}  {best:>9.2f}  "
              f"{single - best:>+7.2f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e15_null_control",
        "question": "how much of E15's best-of-K is order statistics?",
        "checkpoint": str(args.checkpoint),
        "heads": args.heads,
        "seed": args.seed,
        "validation_episodes": len(batches),
        "single_head_degrees": single,
        "curve": curve,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")
    print("  Compare the mixture's (spread, best-of-K) against this curve: on or")
    print("  above it means the diversity was worth nothing that noise would not")
    print("  also have bought.\n")


if __name__ == "__main__":
    main()
