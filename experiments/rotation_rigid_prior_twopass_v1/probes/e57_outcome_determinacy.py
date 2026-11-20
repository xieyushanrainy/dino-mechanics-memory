"""E57: does the INPUT determine the turn magnitude, at this data's resolution?

The question behind every failure in PLAN_V3_MAGNITUDE_TERM_RESULTS_V1.md. E51
found 11.62 deg of error attributable to turn magnitude; four routes reached at
most 23% of it, and E56 showed the best of them damages 78% of the episodes the
trunk already had right. Section 6 now offers one explanation for all four: the
trunk's shrinkage is the error-optimal response to an outcome its input does not
determine, in which case the 11.62 deg is unreachable IN PRINCIPLE rather than
merely unreached.

That is a claim about the DATA, not the model, and it is testable without
training. The structure that makes it cheap: `episode_id` is
`uid__environment__panel_rollout`, so 8 rollouts share an object AND a boundary
configuration, differing only in initial conditions. Geometry is held exactly
fixed for free.

PART A -- pair sensitivity, the direct test. Within each uid+environment group,
every rollout pair gets an input distance (initial velocity, the angular velocity
implied by x0 -> x1, COM height, initial tilt) and an outcome distance (difference
in total turn, and the geodesic between final poses). Bin the pairs by input
distance and read the smallest bin:

  outcome distance -> 0 as input distance -> 0   the map is resolvable; the
                                                 information is there and the
                                                 failures are ours
  outcome distance stays LARGE in the tightest bin
                                                 nearby inputs lead to unrelated
                                                 outcomes. No function of this
                                                 input can predict the outcome,
                                                 the conditional mean is optimal,
                                                 and the shrinkage is correct

PART B -- the operational version, and its control. A kNN on input-only features,
fitted on train and scored on validation, predicting the TRUE total turn. Compared
against the trunk's own predicted turn on the same episodes. This separates two
very different conclusions:

  input-feature kNN ~= the trunk    both hit the same information ceiling
  input-feature kNN << the trunk    the trunk's learned representation beats my
                                    hand-made features, so E55's null was about
                                    MY features and not about the information

Runs on the complete dataset: all 4137 train and 208 validation rigid episodes.
The trunk forward pass is needed only for Part B's control, so it runs on the 208
validation episodes alone and the 4137 cost nothing but loading.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .e51_magnitude_ceiling import log_map

DEG = 180.0 / math.pi

NAMES = [
    "speed", "velocity_dot_gravity", "velocity_dot_normal",
    "spin_rate", "spin_dot_normal", "spin_dot_velocity",
    "height", "tilt_cos", "radius",
    "inertia_0", "inertia_1", "elongation", "boundary_count",
]


def kabsch(source, destination):
    """Rotation taking centred `source` onto centred `destination`."""
    covariance = source.transpose(0, 1) @ destination
    u, _, vh = torch.linalg.svd(covariance)
    sign = torch.sign(torch.linalg.det(u @ vh))
    correction = torch.diag(torch.tensor([1.0, 1.0, float(sign)],
                                         dtype=source.dtype))
    return u @ correction @ vh


def episode(sample):
    """Input-only features, plus the outcome. No model, no truth in the features."""
    batch = {k: (v[None] if torch.is_tensor(v) else v) for k, v in sample.items()}
    targets, _ = targets_and_stages(batch)
    valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
    if int(valid.sum()) < 4:
        return None

    mask = batch["input_mask"][0].bool()
    x0, x1 = batch["x0"][0][mask].double(), batch["x1"][0][mask].double()
    radius = float(targets.radius[0])
    boundaries = ({k: batch[k] for k in BOUNDARY_KEYS}
                  if all(k in batch for k in BOUNDARY_KEYS)
                  else floor_as_boundary(batch["floor_z"]))
    normal = F.normalize(boundaries["boundary_normal"], dim=-1, eps=1e-8)[0, 0].double()
    count = int(boundaries["boundary_mask"][0].sum()) if "boundary_mask" in boundaries else 1

    # the observed step: linear and angular velocity between the two input frames
    com0, com1 = x0.mean(0), x1.mean(0)
    step = kabsch(x0 - com0, x1 - com1)
    spin_axis, spin_angle, _ = log_map(step[None])
    spin_axis, spin_angle = spin_axis[0], float(spin_angle[0])
    velocity = torch.as_tensor(sample["initial_velocity"], dtype=torch.float64)
    speed = float(velocity.norm())
    direction = velocity / max(speed, 1e-9)
    gravity = torch.as_tensor(sample["gravity"], dtype=torch.float64)
    gravity = gravity / gravity.norm().clamp_min(1e-9)

    shape = x1 - com1
    points = shape / max(float(shape.abs().max()), 1e-9)
    eigenvalues = torch.linalg.eigvalsh(points.T @ points / max(points.shape[0], 1))
    eigenvalues = (eigenvalues / eigenvalues.sum().clamp_min(1e-9)).tolist()

    features = [
        speed / max(radius, 1e-9), float(direction @ gravity),
        float(direction @ normal),
        spin_angle, float(spin_axis @ normal), float(spin_axis @ direction),
        float((com1 @ normal) / max(radius, 1e-9)),
        float((step @ normal) @ normal), radius,
        eigenvalues[0], eigenvalues[1],
        eigenvalues[2] / max(eigenvalues[0], 1e-9), float(count),
    ]
    _, truth_angle, _ = log_map(targets.rotation[0])
    final = int(valid.nonzero()[-1])
    return {
        "episode_id": sample["episode_id"], "uid": sample["uid"],
        "environment": sample["environment"],
        "features": features,
        "total_turn": float(truth_angle[final]) * DEG,
        "mean_turn": float(truth_angle[valid].mean()) * DEG,
        "final_rotation": targets.rotation[0, final].double(),
    }


def collect(pool, label, limit=None):
    rows = []
    total = limit or len(pool)
    for index in range(total):
        row = episode(pool[index])
        if row is not None:
            rows.append(row)
        if len(rows) % 250 == 0 and rows:
            print(f"    {label} {len(rows)}/{total}", flush=True)
    return rows


def part_a(rows, bins):
    """Within uid+environment: outcome distance against input distance."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["uid"], row["environment"])].append(row)
    groups = {k: v for k, v in groups.items() if len(v) >= 2}

    features = np.array([r["features"] for r in rows])
    sd = features.std(0)
    sd[sd < 1e-12] = 1.0

    pairs = []
    for members in groups.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                delta = (np.array(a["features"]) - np.array(b["features"])) / sd
                geodesic = float(rotation_geodesic(
                    a["final_rotation"][None], b["final_rotation"][None])) * DEG
                pairs.append((float(np.linalg.norm(delta)),
                              abs(a["total_turn"] - b["total_turn"]), geodesic))
    pairs.sort()
    print(f"\n  PART A -- {len(pairs)} rollout pairs from {len(groups)} "
          f"uid+environment groups (geometry identical within a group)")

    # the spread you would see between unrelated episodes, as the reference
    turns = np.array([r["total_turn"] for r in rows])
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(rows), (20000, 2))
    keep = draws[:, 0] != draws[:, 1]
    unrelated_turn = float(np.abs(turns[draws[keep, 0]] - turns[draws[keep, 1]]).mean())
    sampled = rng.integers(0, len(rows), (2000, 2))
    sampled = sampled[sampled[:, 0] != sampled[:, 1]]
    unrelated_geodesic = float(np.mean([
        float(rotation_geodesic(rows[a]["final_rotation"][None],
                                rows[b]["final_rotation"][None])) * DEG
        for a, b in sampled[:600]]))
    print(f"  reference, two UNRELATED episodes: |turn difference| "
          f"{unrelated_turn:.1f} deg, final-pose geodesic {unrelated_geodesic:.1f} deg")

    array = np.array(pairs)
    edges = np.quantile(array[:, 0], np.linspace(0, 1, bins + 1))
    print(f"\n  {'input distance':<22}{'n':>6}{'|turn diff|':>13}{'pose geodesic':>15}"
          f"{'vs unrelated':>14}")
    rowsout = []
    for b in range(bins):
        low, high = edges[b], edges[b + 1]
        pick = array[(array[:, 0] >= low) & (array[:, 0] <= high)]
        if not len(pick):
            continue
        share = pick[:, 2].mean() / max(unrelated_geodesic, 1e-9)
        print(f"  {f'{low:.2f} - {high:.2f}':<22}{len(pick):>6}"
              f"{pick[:, 1].mean():13.1f}{pick[:, 2].mean():15.1f}{share:13.0%}")
        rowsout.append({"low": float(low), "high": float(high), "pairs": int(len(pick)),
                        "turn_difference": float(pick[:, 1].mean()),
                        "pose_geodesic": float(pick[:, 2].mean()),
                        "share_of_unrelated": float(share)})
    # The quantile bins show the trend; the question is the LIMIT as input
    # distance -> 0, so the tightest pairs get their own rows. If the outcome
    # distance does not fall toward zero here, no function of this input can
    # predict the outcome however well it is fitted.
    print(f"\n  the tightest pairs -- this is where the answer is")
    print(f"  {'closest':<16}{'n':>6}{'max distance':>14}{'|turn diff|':>13}"
          f"{'pose geodesic':>15}{'vs unrelated':>14}")
    tight = []
    for share_of_pairs in (0.002, 0.005, 0.01, 0.02, 0.05):
        take = max(int(len(array) * share_of_pairs), 8)
        pick = array[:take]
        ratio = pick[:, 2].mean() / max(unrelated_geodesic, 1e-9)
        print(f"  {f'{share_of_pairs:.1%}':<16}{take:>6}{pick[:, 0].max():14.3f}"
              f"{pick[:, 1].mean():13.1f}{pick[:, 2].mean():15.1f}{ratio:13.0%}")
        tight.append({"share_of_pairs": share_of_pairs, "pairs": int(take),
                      "max_input_distance": float(pick[:, 0].max()),
                      "turn_difference": float(pick[:, 1].mean()),
                      "pose_geodesic": float(pick[:, 2].mean()),
                      "share_of_unrelated": float(ratio)})
    return {"pairs": len(pairs), "groups": len(groups),
            "unrelated_turn_difference": unrelated_turn,
            "unrelated_geodesic": unrelated_geodesic, "bins": rowsout,
            "tightest": tight}


def part_b(fit, evaluate, k, model, device):
    X = np.array([r["features"] for r in fit])
    y = np.array([r["total_turn"] for r in fit])
    Xe = np.array([r["features"] for r in evaluate])
    ye = np.array([r["total_turn"] for r in evaluate])
    mean, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Z, Ze = (X - mean) / sd, (Xe - mean) / sd

    prediction = np.array([y[np.argsort(((Z - r) ** 2).sum(1))[:k]].mean() for r in Ze])
    ss = float(((ye - y.mean()) ** 2).sum())
    r2_knn = 1 - float(((ye - prediction) ** 2).sum()) / max(ss, 1e-12)

    print(f"\n  PART B -- predicting the TRUE total turn on {len(evaluate)} "
          f"validation episodes")
    print(f"  {'predictor':<34}{'R^2':>8}{'mean |error|':>14}")
    print(f"  {'train mean (no information)':<34}{0.0:8.3f}"
          f"{float(np.abs(ye - y.mean()).mean()):14.1f}")
    print(f"  {f'kNN k={k} on input features':<34}{r2_knn:8.3f}"
          f"{float(np.abs(ye - prediction).mean()):14.1f}")

    out = {"r2_knn_input_features": r2_knn, "k": k,
           "eval_turn_sd": float(ye.std()), "fit_turn_mean": float(y.mean())}
    if model is not None:
        trunk = []
        for index, row in enumerate(evaluate):
            batch = to_device(row["sample"], device)
            with torch.no_grad():
                output = model(**model_inputs(batch))
            targets, _ = targets_and_stages(batch)
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            _, angle, _ = log_map(output.rotation[0])
            trunk.append(float(angle[int(valid.nonzero()[-1])]) * DEG)
            if (index + 1) % 50 == 0:
                print(f"    trunk {index + 1}/{len(evaluate)}", flush=True)
        trunk = np.array(trunk)
        # the trunk shrinks, so its raw magnitude is biased; the fair comparison of
        # INFORMATION is its best affine rescaling, which is what R^2 measures after
        # regressing the truth on it
        slope, intercept = np.polyfit(trunk, ye, 1)
        calibrated = slope * trunk + intercept
        r2_trunk = 1 - float(((ye - calibrated) ** 2).sum()) / max(ss, 1e-12)
        correlation = float(np.corrcoef(trunk, ye)[0, 1])
        print(f"  {'trunk predicted turn, calibrated':<34}{r2_trunk:8.3f}"
              f"{float(np.abs(ye - calibrated).mean()):14.1f}")
        print(f"  (trunk correlation with the truth {correlation:+.3f}; raw trunk "
              f"turn {trunk.mean():.1f} vs truth {ye.mean():.1f} deg)")
        out.update({"r2_trunk_calibrated": r2_trunk,
                    "trunk_correlation": correlation,
                    "trunk_mean_turn": float(trunk.mean()),
                    "truth_mean_turn": float(ye.mean())})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--checkpoint", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--trunk", default="on", choices=("on", "off"),
                        help="off skips Part B's control and the forward passes")
    parser.add_argument("--train-limit", type=int, default=0,
                        help="0 = the complete train split")
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--out", default="runs/plan_v3/e57_determinacy.json")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    train_pool = dataset("new_datasets", manifest, "train",
                         families=("rigid",), seed=42)
    validation_pool = dataset("new_datasets", manifest, "validation",
                              families=("rigid",), seed=42)
    print(f"  complete dataset: {len(train_pool)} train, "
          f"{len(validation_pool)} validation rigid episodes", flush=True)

    fit = collect(train_pool, "train", args.train_limit or len(train_pool))
    evaluate = collect(validation_pool, "validation")
    # Part A pools both splits: it is a question about the data, not about
    # generalisation, and more groups make the tightest bin better populated.
    summary = {"train_episodes": len(fit), "validation_episodes": len(evaluate)}
    summary["part_a"] = part_a(fit + evaluate, args.bins)

    model = None
    if args.trunk == "on":
        device = torch.device("cpu")
        config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
        seed_all(42)
        model = build(config, device, 1, config.model.blocks, "kabsch")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                         weights_only=False)["model"], strict=True)
        model.eval()
        for row, index in zip(evaluate, range(len(evaluate))):
            row["sample"] = validation_pool[index]
    summary["part_b"] = part_b(fit, evaluate, args.k, model,
                               torch.device("cpu") if model is not None else None)

    tight = summary["part_a"]["tightest"][2]   # the closest 1% of pairs
    share = tight["share_of_unrelated"]
    verdict = (
        f"IRREDUCIBLE at this resolution -- the most similar inputs still give "
        f"final poses {tight['pose_geodesic']:.0f} deg apart, {share:.0%} of what "
        f"unrelated episodes give. No function of this input predicts the outcome, "
        f"so the conditional mean is optimal and the trunk's shrinkage is correct"
        if share >= 0.6 else
        f"PARTLY RESOLVABLE -- the tightest inputs give {tight['pose_geodesic']:.0f} "
        f"deg ({share:.0%} of unrelated), so similar inputs do carry similar "
        f"outcomes and the information is partly there" if share >= 0.3 else
        f"RESOLVABLE -- the tightest inputs give {tight['pose_geodesic']:.0f} deg "
        f"({share:.0%} of unrelated); the outcome IS determined at this "
        f"resolution and the failures are ours, not the data's")
    print(f"\n  VERDICT: {verdict}")
    summary["verdict"] = verdict

    for row in evaluate:
        row.pop("sample", None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
