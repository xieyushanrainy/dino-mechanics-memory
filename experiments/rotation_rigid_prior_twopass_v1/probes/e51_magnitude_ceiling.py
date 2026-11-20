"""E51: can matching the turn MAGNITUDE lower rotation error at all?

The gating question for the whole magnitude direction, answered with no training.

PLAN_V2 section 1.1 reads E39's shrinkage -- the trunk turns 0.469x as far as the
truth, over-predicting small turns and under-predicting large ones -- as evidence
that "a large part of the 40 deg error is systematic and therefore correctable".
There is a competing reading. Conditional-mean shrinkage is exactly what an
error-optimal predictor does when the outcome is genuinely uncertain: under a
geodesic or squared loss the conditional mean minimises expected error BY being
less dramatic than any individual outcome. On that reading the shrinkage is not a
bias to remove but the optimal response to a multimodal outcome distribution --
which is what E40 (only 52.7% of episodes contain a stable head), T8 (heading is
the hard half, 26.79 deg held out) and E45 (perfect tilt still leaves 31.03 deg,
essentially all heading) have each found from a different angle.

The two readings make OPPOSITE predictions about one measurement, so measure it.
Keep each predicted rotation's AXIS and replace only its ANGLE:

  oracle   the per-frame true angle. The best any magnitude-only correction can
           do -- a ceiling no loss term can beat, since no term gets the truth.
  global   one scalar on every frame, fitted over the whole set. What a magnitude
           term can realistically achieve, since it learns an average correction.

  error DOWN under oracle -> the axis is sound and magnitude is correctable;
                            the systematic reading holds and a weight exists.
  error UP under oracle   -> the under-rotation IS the mean of an uncertain axis,
                            and no magnitude term at any weight can help. The
                            direction is dead and the problem is selection, which
                            is what E16/E28/E31/E40 each closed.

Reported against the unmodified trunk on the same frames, so the comparison is
within-episode and needs no baseline run.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import axis_angle_rotation
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device

DEG = 180.0 / math.pi


def log_map(rotation):
    """R -> rotation vector. The axis is recovered from the skew part, which is
    ill-conditioned near theta = 0 and pi; both are handled by falling back to a
    zero vector, whose exponential is the identity -- correct at theta = 0, and
    at theta = pi the axis is genuinely ambiguous in sign anyway. Those frames
    are reported so they cannot hide a bad average."""
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(((trace - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7))
    skew = rotation - rotation.transpose(-1, -2)
    vector = torch.stack((
        skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0],
    ), -1)
    sine = torch.sin(angle)
    degenerate = sine.abs() < 1e-4
    axis = vector / (2 * sine.clamp_min(1e-8))[..., None]
    axis = torch.where(degenerate[..., None], torch.zeros_like(axis), axis)
    norm = axis.norm(dim=-1, keepdim=True)
    axis = torch.where(norm > 1e-8, axis / norm.clamp_min(1e-8),
                       torch.zeros_like(axis))
    return axis, angle, degenerate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--checkpoint", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--out", default="runs/plan_v3/e51_magnitude_ceiling.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    pool = dataset("new_datasets", load_manifest(args.manifest), "validation",
                   families=("rigid",), seed=42)
    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                     weights_only=False)["model"], strict=True)
    model.eval()

    def subset(p, count):                     # verbatim from e15's main()
        total = len(p)
        if count >= total:
            return [p[i] for i in range(total)]
        stride = total / count
        return [p[int(i * stride)] for i in range(count)]

    axes, predicted_angle, true_angle, truths, degenerate = [], [], [], [], []
    with torch.no_grad():
        for sample in subset(pool, args.episodes):
            batch = to_device(sample, device)
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            axis, angle, bad = log_map(output.rotation[0])
            _, truth_angle, _ = log_map(targets.rotation[0])
            axes.append(axis[valid])
            predicted_angle.append(angle[valid])
            true_angle.append(truth_angle[valid])
            truths.append(targets.rotation[0][valid])
            degenerate.append(bad[valid])
            print(f"    episode {len(axes)}/{args.episodes}", flush=True)

    axis = torch.cat(axes)
    angle = torch.cat(predicted_angle)
    truth_angle = torch.cat(true_angle)
    truth = torch.cat(truths)
    bad = torch.cat(degenerate)
    frames = int(angle.numel())

    def error_of(new_angle):
        rebuilt = axis_angle_rotation(axis * new_angle[..., None])
        return float((rotation_geodesic(rebuilt, truth) * DEG).mean())

    base = float((rotation_geodesic(
        axis_angle_rotation(axis * angle[..., None]), truth) * DEG).mean())
    oracle = error_of(truth_angle)

    # One global scalar, chosen to minimise error rather than to match the mean
    # ratio -- the kindest version of what a magnitude term can learn.
    scales = np.linspace(0.8, 3.0, 45)
    curve = [(float(s), error_of(angle * float(s))) for s in scales]
    best_scale, best_global = min(curve, key=lambda row: row[1])
    ratio_scale = float(truth_angle.sum() / angle.sum().clamp_min(1e-8))

    print(f"\n  {frames} valid frames over {len(axes)} episodes, "
          f"{int(bad.sum())} with a degenerate axis ({float(bad.float().mean()):.1%})")
    print(f"  mean predicted turn {float(angle.mean()) * DEG:.2f} deg, "
          f"true {float(truth_angle.mean()) * DEG:.2f} deg, "
          f"ratio {float(angle.mean() / truth_angle.mean()):.3f}")
    print(f"\n  KEEP THE PREDICTED AXIS, REPLACE THE ANGLE")
    print(f"    {'trunk, rebuilt':<34}{base:7.2f} deg")
    print(f"    {'oracle per-frame angle':<34}{oracle:7.2f} deg"
          f"   {oracle - base:+.2f}")
    print(f"    {'best single global scale ' + f'({best_scale:.2f}x)':<34}"
          f"{best_global:7.2f} deg   {best_global - base:+.2f}")
    print(f"    {'the ratio-matching scale ' + f'({ratio_scale:.2f}x)':<34}"
          f"{error_of(angle * ratio_scale):7.2f} deg"
          f"   {error_of(angle * ratio_scale) - base:+.2f}")

    print(f"\n  error against the global scale, to see the shape:")
    for scale, value in curve[::6]:
        print(f"    {scale:5.2f}x  {value:7.2f} deg")

    verdict = ("MAGNITUDE IS CORRECTABLE -- the oracle angle lowers error, so the "
               "axis is sound"
               if oracle < base - 0.1 else
               "DEAD END -- even the ORACLE angle does not lower error, so the "
               "under-rotation is the mean of an uncertain axis and no magnitude "
               "term at any weight can help")
    print(f"\n  VERDICT: {verdict}")

    summary = {
        "frames": frames, "episodes": len(axes),
        "degenerate_axis_fraction": float(bad.float().mean()),
        "trunk_rebuilt_degrees": base,
        "oracle_angle_degrees": oracle,
        "oracle_change": oracle - base,
        "best_global_scale": best_scale,
        "best_global_degrees": best_global,
        "best_global_change": best_global - base,
        "ratio_matching_scale": ratio_scale,
        "ratio_matching_degrees": error_of(angle * ratio_scale),
        "turn_ratio": float(angle.mean() / truth_angle.mean()),
        "scale_curve": curve,
        "verdict": verdict,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
