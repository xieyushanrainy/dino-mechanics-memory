"""E59: does FORCE predict the rotation AXIS, where it did not predict magnitude?

E58 found force information worthless for the turn MAGNITUDE: the exact impulse,
application point, torque, implied angular velocity change, mass and material move
R^2 from 0.443 to 0.438. But magnitude is the smaller half of the error. E51 split
the trunk's 40.08 deg into 11.62 deg of magnitude and 28.46 deg of AXIS error, and
torque is the quantity that should set an axis: r x F gives the angular impulse, so
I^-1 (r x F) gives the initial angular velocity direction. If force information is
useful anywhere, it is here.

TWO MEASUREMENTS, and the first needs no fitting at all.

PART 1 -- alignment. The angle between a candidate axis and the true final
rotation axis, over episodes whose total turn is large enough for an axis to mean
anything. Three candidates:

  observed      the x0 -> x1 rotation axis, which the model CAN see
  force         I^-1 (r x F) from the metadata, which it cannot
  angular impulse  r x F itself, before the inertia tensor

  a constant axis (the train mean) is the baseline, and 90 deg is chance for an
  unrelated direction.

PART 2 -- regression, the same feature-group ablation as E58 but predicting the
3-vector axis, scored as the mean angle to the truth.

  force closes a visible gap   torque carries axis information the model lacks,
                               and feeding it in is actionable -- and it would
                               attack the LARGER half of the error
  force adds nothing here too  the outcome's axis is as unpredictable as its
                               magnitude, and E57's reading covers the whole error

ONE FILTER THAT MATTERS. A rotation by a tiny angle has an ill-conditioned axis,
so episodes below --min-turn are dropped and the count is reported. Without it the
noise in near-zero rotations would dominate every mean.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.data import dataset, load_manifest
from dino_mechanics_memory.training import seed_all

from .e58_force_information import collect, manifest_index, GROUPS

DEG = 180.0 / math.pi


def unit(v):
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, np.maximum(norm, 1e-12))


def angle_between(a, b):
    """Degrees between unit vectors, row-wise. 90 is chance, 0 is perfect."""
    dot = np.clip((unit(a) * unit(b)).sum(-1), -1.0, 1.0)
    return np.degrees(np.arccos(dot))


def assemble(rows, groups):
    return np.array([sum((r[g] for g in groups), []) for r in rows])


def predict_axis(fit, evaluate, groups, k):
    """kNN (average the neighbours' axes) and ridge (3 components, then
    normalise). Both are scored as the mean angle to the true axis."""
    X, Xe = assemble(fit, groups), assemble(evaluate, groups)
    Y = unit([r["axis_final"] for r in fit])
    Ye = unit([r["axis_final"] for r in evaluate])
    mean, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Z, Ze = (X - mean) / sd, (Xe - mean) / sd

    knn = np.array([Y[np.argsort(((Z - r) ** 2).sum(1))[:k]].mean(0) for r in Ze])
    A = Z.T @ Z + 1.0 * np.eye(Z.shape[1])
    weights = np.linalg.solve(A, Z.T @ (Y - Y.mean(0)))
    ridge = Ze @ weights + Y.mean(0)
    return (float(angle_between(knn, Ye).mean()),
            float(angle_between(ridge, Ye).mean()), X.shape[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--min-turn", type=float, default=20.0,
                        help="degrees of total turn below which the axis is "
                             "ill-conditioned and the episode is dropped")
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--out", default="runs/plan_v3/e59_axis_information.json")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    index = manifest_index(args.manifest)
    seed_all(42)
    train_pool = dataset("new_datasets", manifest, "train", families=("rigid",), seed=42)
    validation_pool = dataset("new_datasets", manifest, "validation",
                              families=("rigid",), seed=42)
    print(f"  complete dataset: {len(train_pool)} train, "
          f"{len(validation_pool)} validation rigid episodes", flush=True)

    fit_all = collect(train_pool, index, "train", args.train_limit or len(train_pool))
    eval_all = collect(validation_pool, index, "validation")
    fit = [r for r in fit_all if r["total_turn"] >= args.min_turn]
    evaluate = [r for r in eval_all if r["total_turn"] >= args.min_turn]
    print(f"\n  kept turns >= {args.min_turn:g} deg: {len(fit)}/{len(fit_all)} train, "
          f"{len(evaluate)}/{len(eval_all)} validation")

    truth = unit([r["axis_final"] for r in evaluate])
    mean_axis = unit([unit([r["axis_final"] for r in fit]).mean(0)])
    rng = np.random.default_rng(42)
    random_axis = unit(rng.normal(size=(len(evaluate), 3)))

    print(f"\n  PART 1 -- angle to the TRUE final rotation axis, no fitting")
    print(f"  {'candidate axis':<34}{'mean':>8}{'median':>9}{'<30 deg':>9}")
    candidates = {
        "observed (x0 -> x1), model sees it": [r["axis_observed"] for r in evaluate],
        "force: I^-1 (r x F)": [r["axis_force"] for r in evaluate],
        "angular impulse r x F": [r["axis_angular_impulse"] for r in evaluate],
        "force axis vs the OBSERVED axis": None,
        "boundary normal": [r["boundary_normal"] for r in evaluate],
        "constant: the train mean axis": np.repeat(mean_axis, len(evaluate), 0),
        "a random direction (chance)": random_axis,
    }
    part1 = {}
    for label, candidate in candidates.items():
        # the sign-convention check: how close is the physics-derived axis to the
        # one the model can observe? E58 records why this needs a flip.
        reference = truth
        if candidate is None:
            candidate = [r["axis_force"] for r in evaluate]
            reference = [r["axis_observed"] for r in evaluate]
        error = angle_between(candidate, reference)
        part1[label] = {"mean": float(error.mean()), "median": float(np.median(error)),
                        "within_30": float((error < 30).mean())}
        print(f"  {label:<34}{error.mean():8.1f}{np.median(error):9.1f}"
              f"{float((error < 30).mean()):9.0%}")

    chance = part1["a random direction (chance)"]["mean"]

    print(f"\n  PART 1b -- how fast does the initial axis stop predicting? The same")
    print(f"  candidates against the true axis at several horizons.")
    print(f"  {'horizon':<16}{'n':>6}{'observed':>11}{'force':>9}{'turn so far':>13}")
    decay = {}
    for name, label in (("h5", "frame 5"), ("h15", "frame 15"),
                        ("h30", "frame 30"), ("final", "final")):
        key = f"axis_{name}" if name != "final" else "axis_final"
        subset = [r for r in evaluate if key in r]
        if len(subset) < 20:
            continue
        target = unit([r[key] for r in subset])
        observed_error = angle_between([r["axis_observed"] for r in subset], target)
        force_error = angle_between([r["axis_force"] for r in subset], target)
        turn = (np.mean([r[f"turn_{name}"] for r in subset])
                if name != "final" else np.mean([r["total_turn"] for r in subset]))
        decay[label] = {"episodes": len(subset),
                        "observed_degrees": float(observed_error.mean()),
                        "force_degrees": float(force_error.mean()),
                        "turn_so_far": float(turn)}
        print(f"  {label:<16}{len(subset):>6}{observed_error.mean():11.1f}"
              f"{force_error.mean():9.1f}{turn:13.1f}")
    print(f"  (chance is {chance:.1f} deg. A rising trend means the initial spin "
          f"axis stops\n   predicting the pose as the body bounces.)")

    print(f"\n  PART 2 -- predicting the axis, mean angle to the truth (lower better)")
    print(f"  {'features':<30}{'dims':>6}{'kNN':>8}{'ridge':>8}{'BEST':>8}")
    combinations = [
        ("base (what the model sees)", ["base"]),
        ("base + orient", ["base", "orient"]),
        ("base + force", ["base", "force"]),
        ("base + application point", ["base", "application"]),
        ("base + force + application", ["base", "force", "application"]),
        ("base + force + appl + orient", ["base", "force", "application", "orient"]),
        ("everything", ["base", "orient", "force", "application", "material"]),
        ("force alone", ["force"]),
        ("force + application alone", ["force", "application"]),
    ]
    part2, scores = {}, {}
    for label, groups in combinations:
        knn, ridge, dims = predict_axis(fit, evaluate, groups, args.k)
        best = min(knn, ridge)
        scores[label] = best
        part2[label] = {"groups": groups, "dims": dims, "knn_degrees": knn,
                        "ridge_degrees": ridge, "best_degrees": best}
        print(f"  {label:<30}{dims:>6}{knn:8.1f}{ridge:8.1f}{best:8.1f}")

    base = scores["base (what the model sees)"]
    with_force = min(scores["base + force"], scores["base + application point"],
                     scores["base + force + application"])
    best_label = min(scores, key=scores.get)
    print(f"\n  base {base:.1f} deg, with force {with_force:.1f} deg "
          f"({base - with_force:+.1f}), best '{best_label}' {scores[best_label]:.1f}")
    print(f"  chance is {chance:.1f} deg; the constant train-mean axis is "
          f"{part1['constant: the train mean axis']['mean']:.1f}")

    gain = base - with_force
    verdict = (
        f"FORCE CARRIES AXIS INFORMATION -- adding it improves the predicted axis "
        f"by {gain:.1f} deg, and the axis is the LARGER half of the error (28.46 of "
        f"40.08). Feeding torque to the model is actionable"
        if gain >= 3.0 else
        f"MARGINAL -- force improves the axis by {gain:.1f} deg" if gain >= 1.0 else
        f"NO -- force improves the axis by {gain:.1f} deg. The axis is as "
        f"unpredictable as the magnitude was, so E57's reading covers the whole "
        f"error and not just its smaller half")
    print(f"\n  VERDICT: {verdict}")

    summary = {"train_episodes": len(fit), "validation_episodes": len(evaluate),
               "min_turn": args.min_turn, "part1_alignment": part1,
               "part2_regression": part2, "horizon_decay": decay,
               "verdict": verdict}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
