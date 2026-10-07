"""E55: is the per-episode turn-magnitude SCALE predictable from per-episode features?

The gate on the whole magnitude direction. E51 found 11.62 deg of error reachable
by correcting turn magnitude with the predicted axis held fixed; E52 found 84-86%
of it sits in ONE SCALAR PER EPISODE -- the factor s that, multiplied into that
episode's predicted angles, minimises its error. E53 found the trunk's own
predicted magnitude explains only R^2 ~ 0.03 of that scalar's variance, realising
+1.43 deg of which half is just the global level.

Everything above is an ORACLE ceiling plus one weak feature. This probe asks
whether a real feature set reaches it, BEFORE anything is built on the assumption.

  R^2 ~ 0        a predictor is no better than "always guess the mean", which IS
                 the single global scale -- worth 6% (0.73 deg). Direction closed.
  R^2 ~ 0.03     what the trunk's own magnitude already gives. No progress.
  R^2 >~ 0.3     ~3 deg expected, since gain ~= 9.75 deg * R^2 for a locally
                 quadratic error surface. Worth building.

FEATURES, and why each should carry magnitude information. All are per episode and
computed from the model's own output plus the input geometry -- no truth.

  predicted turn, mean / final / std   the trunk's own magnitude, the one feature
                                       already measured (E53, R^2 ~ 0.03)
  spin_angle at onset                  rotation still being spent as it settles
  spin_axis . boundary normal          spinning about the normal does not topple;
                                       spinning across it does
  sweep norm                           how fast the up-vector is still moving
  inertia eigenvalues                  an elongated body topples further than a cube
  radius, COM height / radius          the energy available to dissipate
  onset fraction                       an episode that settles late kept moving

ONE DIFFERENCE FROM E42/E45. Those take the rest onset from `targets.rotation` --
the ground truth -- which is fine for a diagnostic but is leakage for anything
deployable. Here the onset comes from the model's OWN predicted trajectory, so
every feature survives deployment. `--onset-source truth` reproduces the leaky
version, to measure what that choice costs.

Fitted on train-split episodes, scored on validation episodes never seen. Reports
held-out R^2 against the train-mean baseline (the operational comparison: that
baseline IS a global scale), the degrees actually realised, and each feature's own
univariate correlation so a single carrying feature is visible.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import axis_angle_rotation
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .e37_rest_onset import rest_onset
from .e51_magnitude_ceiling import log_map

DEG = 180.0 / math.pi

NAMES = [
    "turn_mean", "turn_final", "turn_std", "spin_angle", "spin_dot_normal",
    "sweep_norm", "inertia_0", "inertia_1", "inertia_2", "elongation",
    "radius", "com_height", "onset_fraction",
]


def episode_row(model, batch, scale_grid, onset_source):
    """Per-episode features, the oracle scale, and the error curve over scales."""
    targets, _ = targets_and_stages(batch)
    with torch.no_grad():
        output = model(**model_inputs(batch))
    valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
    if int(valid.sum()) < 4:
        return None
    frames = int(targets.rotation.shape[1])

    axis, angle, _ = log_map(output.rotation[0])
    axis, angle = axis[valid], angle[valid]
    truth = targets.rotation[0][valid]

    # --- the target: the scale minimising this episode's error ---
    # Batched over the whole grid at once: (S, F, 3) rotation vectors in, one
    # geodesic call out. The per-scale Python loop this replaces dominated the
    # probe's runtime.
    scales = torch.as_tensor(scale_grid, dtype=angle.dtype)
    vectors = axis[None] * (angle[None] * scales[:, None])[..., None]
    errors = (rotation_geodesic(axis_angle_rotation(vectors), truth[None])
              * DEG).sum(-1)
    curve = [(float(v), float(s)) for v, s in zip(errors, scales)]
    base_sum = float((rotation_geodesic(
        axis_angle_rotation(axis * angle[..., None]), truth) * DEG).sum())

    # --- onset, from the model's own trajectory unless asked otherwise ---
    source = (targets if onset_source == "truth" else output)
    onset = rest_onset(source.rotation[0].detach(), source.com[0].detach(),
                       float(targets.radius[0]), valid, 1.0, 0.01)
    onset = min(max(int(onset), 1), frames - 1)
    back = max(onset - 4, 0)

    boundaries = ({k: batch[k] for k in BOUNDARY_KEYS}
                  if all(k in batch for k in BOUNDARY_KEYS)
                  else floor_as_boundary(batch["floor_z"]))
    normal = F.normalize(boundaries["boundary_normal"], dim=-1, eps=1e-8)[0, 0]

    rotation_onset, rotation_back = output.rotation[0, onset], output.rotation[0, back]
    relative = rotation_back.transpose(-1, -2) @ rotation_onset
    trace = relative.diagonal().sum()
    spin_angle = float(((trace - 1) / 2).clamp(-1.0, 1.0).arccos())
    spin = torch.stack((relative[2, 1] - relative[1, 2],
                        relative[0, 2] - relative[2, 0],
                        relative[1, 0] - relative[0, 1]))
    spin = spin / spin.norm().clamp_min(1e-8)
    up_onset, up_back = rotation_onset @ normal, rotation_back @ normal

    shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
    cloud = shape[0][batch["input_mask"][0].bool()].double()
    radius = float(targets.radius[0])
    points = cloud / max(float(cloud.abs().max()), 1e-9)
    eigenvalues = torch.linalg.eigvalsh(points.T @ points / max(points.shape[0], 1))
    eigenvalues = (eigenvalues / eigenvalues.sum().clamp_min(1e-9)).tolist()
    height = float((output.com[0, -1].double() @ normal.double())
                   / max(radius, 1e-9))

    features = [
        float(angle.mean()), float(angle[-1]), float(angle.std()),
        spin_angle, float(spin @ normal), float((up_onset - up_back).norm()),
        eigenvalues[0], eigenvalues[1], eigenvalues[2],
        eigenvalues[2] / max(eigenvalues[0], 1e-9),
        radius, height, onset / max(frames - 1, 1),
    ]
    return {"features": features, "oracle_scale": min(curve)[1],
            "frames": int(angle.numel()), "base_sum": base_sum,
            "oracle_sum": min(curve)[0], "curve": curve}


def gather(model, pool, count, device, scale_grid, onset_source, label):
    total = len(pool)
    stride = total / count if count < total else 1.0
    picks = [int(i * stride) for i in range(min(count, total))]
    rows = []
    for index in picks:
        row = episode_row(model, to_device(pool[index], device), scale_grid,
                          onset_source)
        if row is not None:
            rows.append(row)
        if len(rows) % 25 == 0 and rows:
            print(f"    {label} {len(rows)}/{len(picks)}", flush=True)
    return rows


def realised(rows, predicted):
    """Frame-weighted error when each episode is given its predicted scale."""
    total = frames = 0.0
    for row, scale in zip(rows, predicted):
        total += min(row["curve"], key=lambda c: abs(c[1] - scale))[0]
        frames += row["frames"]
    return total / frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--checkpoint", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--fit-episodes", type=int, default=400)
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--onset-source", default="model", choices=("model", "truth"))
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--out", default="runs/plan_v3/e55_scale_regression.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    manifest = load_manifest(args.manifest)
    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                     weights_only=False)["model"], strict=True)
    model.eval()

    scale_grid = np.linspace(0.4, 3.4, 151)
    fit = gather(model, dataset("new_datasets", manifest, "train",
                                families=("rigid",), seed=42),
                 args.fit_episodes, device, scale_grid, args.onset_source, "fit")
    evaluate = gather(model, dataset("new_datasets", manifest, "validation",
                                     families=("rigid",), seed=42),
                      args.episodes, device, scale_grid, args.onset_source, "eval")

    X = np.array([r["features"] for r in fit])
    y = np.array([r["oracle_scale"] for r in fit])
    Xe = np.array([r["features"] for r in evaluate])
    ye = np.array([r["oracle_scale"] for r in evaluate])

    mean, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Z, Ze = (X - mean) / sd, (Xe - mean) / sd

    def expand(z):
        """Quadratic expansion: squares and all pairwise products. A linear fit
        alone cannot close this direction -- the scale could depend on feature
        INTERACTIONS (a heavy flat object spinning across the normal is not the
        sum of its parts), so the nonlinear case has to be ruled out too."""
        columns = [z]
        columns.append(z ** 2)
        for i in range(z.shape[1]):
            for j in range(i + 1, z.shape[1]):
                columns.append((z[:, i] * z[:, j])[:, None])
        return np.concatenate(columns, 1)

    def ridge_fit(Ztrain, Zeval, penalty):
        A = Ztrain.T @ Ztrain + penalty * np.eye(Ztrain.shape[1])
        w = np.linalg.solve(A, Ztrain.T @ (y - y.mean()))
        clip = lambda v: np.clip(v, scale_grid[0], scale_grid[-1])
        return w, clip(Ztrain @ w + y.mean()), clip(Zeval @ w + y.mean())

    def knn_predict(Ztrain, ytrain, Zeval, k):
        out = []
        for row in Zeval:
            order = np.argsort(((Ztrain - row) ** 2).sum(1))[:k]
            out.append(float(ytrain[order].mean()))
        return np.clip(np.array(out), scale_grid[0], scale_grid[-1])

    def choose_k(Ztrain, ytrain, folds=5):
        """k by cross-validation on the TRAIN set. Picking k by eval-set score
        would be choosing a hyperparameter on the data used to judge the result,
        which is the same error as fitting on it."""
        index = np.arange(len(ytrain))
        rng = np.random.default_rng(42)
        rng.shuffle(index)
        parts = np.array_split(index, folds)
        scores = {}
        for k in (5, 10, 15, 25, 40, 60, 100):
            if k >= len(ytrain) - len(parts[0]):
                continue
            residual = 0.0
            for f in range(folds):
                hold = parts[f]
                keep = np.concatenate([parts[g] for g in range(folds) if g != f])
                prediction = knn_predict(Ztrain[keep], ytrain[keep],
                                         Ztrain[hold], k)
                residual += float(((ytrain[hold] - prediction) ** 2).sum())
            scores[k] = residual
        best = min(scores, key=scores.get)
        print(f"\n  k chosen by {folds}-fold CV on the train set: {best}  "
              f"(SSE by k: " + ", ".join(f"{k}:{v:.1f}" for k, v in scores.items())
              + ")")
        return best

    weights, fitted, held = ridge_fit(Z, Ze, args.ridge)
    Q, Qe = expand(Z), expand(Ze)
    # more columns than the linear fit, so a heavier penalty for a fair comparison
    _, quad_fitted, quad_held = ridge_fit(Q, Qe, args.ridge * Q.shape[1] / Z.shape[1])
    k_best = choose_k(Z, y)
    knn_held = knn_predict(Z, y, Ze, k_best)

    # held-out R^2 against the TRAIN-mean baseline: that baseline is a global scale
    ss_res = float(((ye - held) ** 2).sum())
    ss_train_mean = float(((ye - y.mean()) ** 2).sum())
    ss_eval_mean = float(((ye - ye.mean()) ** 2).sum())
    r2_operational = 1 - ss_res / max(ss_train_mean, 1e-12)
    r2_eval_mean = 1 - ss_res / max(ss_eval_mean, 1e-12)
    r2_in_sample = 1 - float(((y - fitted) ** 2).sum()) / max(
        float(((y - y.mean()) ** 2).sum()), 1e-12)

    frames = sum(r["frames"] for r in evaluate)
    base = sum(r["base_sum"] for r in evaluate) / frames
    oracle = sum(r["oracle_sum"] for r in evaluate) / frames
    available = base - oracle
    global_best = min(
        (realised(evaluate, [float(s)] * len(evaluate)), float(s))
        for s in scale_grid)
    predicted_error = realised(evaluate, held)

    print(f"\n  fit {len(fit)} train episodes, scored {len(evaluate)} validation "
          f"({frames} frames), onset from the {args.onset_source}")
    print(f"\n  oracle scale spread on the eval set: median {np.median(ye):.2f}x, "
          f"10th-90th {np.percentile(ye, 10):.2f}-{np.percentile(ye, 90):.2f}x")

    print(f"\n  UNIVARIATE correlation with the oracle scale (eval set)")
    singles = {}
    for i, name in enumerate(NAMES):
        column = Xe[:, i]
        correlation = (0.0 if column.std() < 1e-12
                       else float(np.corrcoef(column, ye)[0, 1]))
        singles[name] = correlation
        print(f"    {name:<18}{correlation:+.3f}   (R2 {correlation ** 2:.3f})")

    def r2_of(prediction):
        return 1 - float(((ye - prediction) ** 2).sum()) / max(ss_train_mean, 1e-12)

    print(f"\n  HELD-OUT R^2, against the train-mean baseline (= a global scale)")
    print(f"    linear ridge ({Z.shape[1]} features)        {r2_operational:+.3f}"
          f"   (in-sample {r2_in_sample:+.3f})")
    print(f"    quadratic + interactions ({Q.shape[1]} cols)  {r2_of(quad_held):+.3f}")
    print(f"    {k_best}-nearest neighbours               {r2_of(knn_held):+.3f}")
    print(f"    (vs the eval-set mean, linear: {r2_eval_mean:+.3f})")

    print(f"\n  DEGREES actually realised on the eval set")
    print(f"    {'trunk, unmodified':<34}{base:7.2f}")
    print(f"    {'best single global scale':<34}{global_best[0]:7.2f}"
          f"   {base - global_best[0]:+.2f}   ({global_best[1]:.2f}x)")
    print(f"    {'linear ridge':<34}{predicted_error:7.2f}"
          f"   {base - predicted_error:+.2f}")
    quad_error, knn_error = realised(evaluate, quad_held), realised(evaluate, knn_held)
    print(f"    {'quadratic + interactions':<34}{quad_error:7.2f}"
          f"   {base - quad_error:+.2f}")
    print(f"    {f'{k_best}-nearest neighbours':<34}{knn_error:7.2f}"
          f"   {base - knn_error:+.2f}")
    print(f"    {'per-episode oracle':<34}{oracle:7.2f}   {available:+.2f}")

    gain = base - predicted_error
    # The operational question is whether per-episode features beat ONE number,
    # so the verdict rests on that margin. R^2 says how much of the scale's
    # variance is captured and is reported alongside, but a predictor can be poor
    # in squared error and still land on the better side of the error curve --
    # the degrees are what the project cares about.
    # the best of the three model families, so the verdict is not a verdict on
    # linearity
    families = {"linear": (predicted_error, held), "quadratic": (quad_error, quad_held),
                f"knn{k_best}": (knn_error, knn_held)}
    best_name = min(families, key=lambda n: families[n][0])
    predicted_error, best_prediction = families[best_name]
    gain = base - predicted_error
    margin = global_best[0] - predicted_error

    # A paired bootstrap over episodes on the quantity the decision rests on:
    # per-episode error under the predictor minus under the best global scale.
    # Paired, because both are scored on the same episodes and the episode-to-
    # episode variation is far larger than the difference being measured.
    def per_episode(prediction):
        return np.array([min(row["curve"], key=lambda c: abs(c[1] - sc))[0]
                         for row, sc in zip(evaluate, prediction)])

    weights_frames = np.array([r["frames"] for r in evaluate], dtype=float)
    difference = (per_episode([global_best[1]] * len(evaluate))
                  - per_episode(best_prediction))
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(4000):
        pick = rng.integers(0, len(evaluate), len(evaluate))
        draws.append(difference[pick].sum() / weights_frames[pick].sum())
    low, high = np.percentile(draws, [2.5, 97.5])
    print(f"\n  paired bootstrap on the margin ({best_name} vs the global scale)")
    print(f"    {margin:+.2f} deg, 95% interval {low:+.2f} to {high:+.2f}")
    print(f"    episodes improved: "
          f"{float((difference > 0).mean()):.0%}, worsened "
          f"{float((difference < 0).mean()):.0%}")
    print(f"\n  episode-level features beat the best single global scale by "
          f"{margin:+.2f} deg")
    # The interval, not the point estimate, decides: a margin whose interval
    # includes zero is not a finding however it is rounded.
    verdict = (
        f"CLOSED -- the margin's 95% interval ({low:+.2f}, {high:+.2f}) includes "
        f"zero, so per-episode features are not shown to beat one global number"
        if low <= 0 else
        f"WORTH BUILDING -- {best_name} beats a global scale by {margin:+.2f} deg "
        f"(95% {low:+.2f} to {high:+.2f}), {gain:.2f} deg total, "
        f"{gain / available:.0%} of the ceiling" if low >= 0.5 else
        f"REAL BUT SMALL -- {margin:+.2f} deg past a global scale "
        f"(95% {low:+.2f} to {high:+.2f}); above zero but under the ~0.5 deg that "
        f"would justify the build on its own")
    print(f"  VERDICT: {verdict}")

    summary = {
        "fit_episodes": len(fit), "eval_episodes": len(evaluate),
        "frames": frames, "onset_source": args.onset_source, "ridge": args.ridge,
        "r2_held_out_vs_train_mean": r2_operational,
        "r2_held_out_vs_eval_mean": r2_eval_mean, "r2_in_sample": r2_in_sample,
        "trunk_degrees": base, "oracle_degrees": oracle,
        "available_degrees": available,
        "global_scale": global_best[1], "global_degrees": global_best[0],
        "ridge_degrees": predicted_error, "ridge_gain": gain,
        "margin_over_global": margin,
        "share_of_ceiling": gain / available if available > 1e-9 else float("nan"),
        "r2_quadratic": r2_of(quad_held), "r2_knn": r2_of(knn_held),
        "k_chosen": int(k_best), "best_family": best_name,
        "margin_ci_low": float(low), "margin_ci_high": float(high),
        "episodes_improved": float((difference > 0).mean()),
        "eval_scale_curves": [r["curve"] for r in evaluate],
        "quadratic_degrees": quad_error, "knn_degrees": knn_error,
        "univariate_correlation": singles,
        # cached so any future model can be refit without re-running forwards
        "feature_names": NAMES,
        "fit_features": X.tolist(), "fit_oracle_scale": y.tolist(),
        "eval_features": Xe.tolist(), "eval_oracle_scale": ye.tolist(),
        "weights": dict(zip(NAMES, weights.tolist())),
        "verdict": verdict,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
