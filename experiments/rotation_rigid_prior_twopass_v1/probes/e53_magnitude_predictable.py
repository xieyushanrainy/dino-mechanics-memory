"""E53: is the per-episode turn magnitude PREDICTABLE from what the trunk emits?

E52 found 84-85% of E51's 11.62 deg reachable from one scalar per episode. That
is an ORACLE ceiling, chosen on the episodes it is scored on, so it says nothing
about whether a predictor can get there. This probe asks the cheapest possible
version of the question: forget new features, and use only the magnitude the
trunk ALREADY predicts for that episode.

If the trunk's own predicted magnitude ranks episodes correctly -- if the
episodes it says turn far really do turn far -- then a one-dimensional
recalibration recovers much of the 9.75 deg with no new features, no training and
one fitted curve. If it does not, the trunk's magnitude carries no usable
episode-level signal, the direction needs E45's geometric features, and that is a
real piece of work rather than a calibration.

METHOD, and the reason it is not circular. The recalibration is fitted on
TRAIN-split episodes and evaluated on the 64 validation episodes the rest of this
plan reports -- never fitted on what it is scored on. Three predictors, each
mapping the trunk's mean predicted turn for an episode to a constant angle for
it, since E52 found a per-episode constant angle is worth as much as rescaling
the per-frame profile:

  constant   the single best value over the fit set, ignoring the input. The
             control: any gain a real predictor shows must beat THIS, not zero.
  linear     one slope and intercept.
  binned     a piecewise constant over octiles of the predicted magnitude, which
             can express any monotone shape the linear fit cannot.

TWO PARAMETERISATIONS, and the difference between them is the main finding here.
E52 measured the per-episode oracle CONSTANT ANGLE (85% of the available error)
and the per-episode oracle SCALE on the trunk's own angles (84%) as very nearly
equal. That equivalence holds ONLY for oracles. Under a predictor with error it
collapses:

  angle   replaces the trunk's per-frame profile with one number. A wrong number
          discards the trajectory -- the `constant` row costs 7.5 deg, WORSE than
          doing nothing at all.
  scale   multiplies the trunk's own per-frame angles. A wrong factor still
          preserves the shape of the motion, so the failure is graceful.

A first version of this probe measured only `angle`, concluded the trunk's
magnitude was barely usable, and was testing the fragile parameterisation. Both
are reported now, because the gap between them IS the result: it says the
within-episode profile the trunk predicts is worth keeping even though E52 showed
an oracle does not need it.

The headline is the correlation between the trunk's predicted magnitude and the
per-episode oracle value. Everything else follows from it.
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
from .e51_magnitude_ceiling import log_map

DEG = 180.0 / math.pi


def score(axis, truth, angles):
    rebuilt = axis_angle_rotation(axis * angles[..., None])
    return float((rotation_geodesic(rebuilt, truth) * DEG).sum())


def collect(model, samples, device, angle_grid, scale_grid, label):
    """Per episode: the trunk's mean predicted turn, and the error curve over
    BOTH parameterisations, so a predictor can be scored without re-forwarding."""
    rows = []
    with torch.no_grad():
        for sample in samples:
            batch = to_device(sample, device)
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            axis, angle, _ = log_map(output.rotation[0])
            axis, angle = axis[valid], angle[valid]
            truth = targets.rotation[0][valid]
            _, truth_angle, _ = log_map(targets.rotation[0])
            angle_curve = [
                (score(axis, truth, torch.full_like(angle, float(a))), float(a))
                for a in angle_grid
            ]
            scale_curve = [
                (score(axis, truth, angle * float(s)), float(s))
                for s in scale_grid
            ]
            rows.append({
                "predicted_mean": float(angle.mean()),
                "truth_mean": float(truth_angle[valid].mean()),
                "oracle_angle": min(angle_curve)[1],
                "oracle_scale": min(scale_curve)[1],
                "frames": int(angle.numel()),
                "base_sum": score(axis, truth, angle),
                "oracle_angle_sum": min(angle_curve)[0],
                "oracle_scale_sum": min(scale_curve)[0],
                "angle_curve": angle_curve, "scale_curve": scale_curve,
            })
            print(f"    {label} {len(rows)}/{len(samples)}", flush=True)
    return rows


def apply_predictor(rows, predict, key):
    """Frame-weighted error when each episode is given the value `predict` says.
    Scored off the precomputed curve at its nearest grid point."""
    total = frames = 0.0
    for row in rows:
        wanted = predict(row["predicted_mean"])
        total += min(row[key], key=lambda c: abs(c[1] - wanted))[0]
        frames += row["frames"]
    return total / frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--checkpoint", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--fit-episodes", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--out", default="runs/plan_v3/e53_predictable.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    manifest = load_manifest(args.manifest)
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

    angle_grid = np.linspace(0.0, math.pi, 121)
    scale_grid = np.linspace(0.4, 3.4, 151)
    train_pool = dataset("new_datasets", manifest, "train",
                         families=("rigid",), seed=42)
    validation_pool = dataset("new_datasets", manifest, "validation",
                              families=("rigid",), seed=42)
    fit_rows = collect(model, subset(train_pool, args.fit_episodes), device,
                       angle_grid, scale_grid, "fit")
    eval_rows = collect(model, subset(validation_pool, args.episodes), device,
                        angle_grid, scale_grid, "eval")

    x = np.array([r["predicted_mean"] for r in fit_rows])
    xe = np.array([r["predicted_mean"] for r in eval_rows])
    frames = sum(r["frames"] for r in eval_rows)
    base = sum(r["base_sum"] for r in eval_rows) / frames

    print(f"\n  fit on {len(fit_rows)} TRAIN episodes, scored on "
          f"{len(eval_rows)} validation episodes ({frames} frames)")
    results = {}
    for target, key, label in (("oracle_angle", "angle_curve", "constant angle"),
                               ("oracle_scale", "scale_curve", "scale")):
        y = np.array([r[target] for r in fit_rows])
        ye = np.array([r[target] for r in eval_rows])
        oracle = sum(r[target.replace("oracle_", "oracle_") + "_sum"]
                     for r in eval_rows) / frames
        available = base - oracle
        correlation_fit = float(np.corrcoef(x, y)[0, 1])
        correlation_eval = float(np.corrcoef(xe, ye)[0, 1])

        constant = float(np.median(y))
        slope, intercept = np.polyfit(x, y, 1)
        edges = np.quantile(x, np.linspace(0, 1, args.bins + 1)[1:-1])
        assignment = np.digitize(x, edges)
        binned = [float(np.median(y[assignment == b])) if (assignment == b).any()
                  else constant for b in range(args.bins)]
        lo, hi = (0.0, math.pi) if target == "oracle_angle" else (0.4, 3.4)
        predictors = {
            "constant": lambda m, c=constant: c,
            "linear": lambda m, s_=slope, i=intercept: float(np.clip(s_ * m + i, lo, hi)),
            "binned": lambda m, b=binned, e=edges: b[int(np.digitize([m], e)[0])],
        }
        scores = {name: apply_predictor(eval_rows, fn, key)
                  for name, fn in predictors.items()}

        print(f"\n  === predicting the per-episode {label.upper()} ===")
        print(f"  correlation with the trunk's own magnitude: "
              f"fit {correlation_fit:+.3f}, eval {correlation_eval:+.3f}")
        print(f"  {'predictor':<22}{'error':>8}{'gain':>8}{'of avail':>10}")
        print(f"  {'trunk, unmodified':<22}{base:8.2f}")
        for name in ("constant", "linear", "binned"):
            gain = base - scores[name]
            print(f"  {name:<22}{scores[name]:8.2f}{gain:+8.2f}"
                  f"{gain / available if available > 1e-9 else float('nan'):9.0%}")
        print(f"  {'per-episode oracle':<22}{oracle:8.2f}{available:+8.2f}{1:9.0%}")
        results[label] = {
            "correlation_fit": correlation_fit, "correlation_eval": correlation_eval,
            "oracle_degrees": oracle, "available_degrees": available,
            "scores": scores, "gains": {k: base - v for k, v in scores.items()},
            "best_gain": max(base - v for v in scores.values()),
            "best_share": max(base - v for v in scores.values()) / available,
            "linear_slope": float(slope), "linear_intercept": float(intercept),
            "binned_values": binned,
        }

    angle_best = results["constant angle"]["best_gain"]
    scale_best = results["scale"]["best_gain"]
    print(f"\n  THE PARAMETERISATION GAP: best realised gain is "
          f"{angle_best:+.2f} deg replacing the angle, "
          f"{scale_best:+.2f} deg scaling it.")
    print(f"  Both oracles were within 0.2 deg of each other (E52). Under a real")
    print(f"  predictor they are not interchangeable, and scaling keeps the")
    print(f"  trunk's own per-frame profile, which is why.")

    summary = {
        "fit_episodes": len(fit_rows), "eval_episodes": len(eval_rows),
        "frames": frames, "trunk_degrees": base,
        "by_parameterisation": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
