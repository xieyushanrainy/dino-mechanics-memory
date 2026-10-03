#!/usr/bin/env python3
"""Three design questions answered from the Kubric dataset, before building anything.

Q1  IS A GENERATIVE MODEL WARRANTED?
    The E8 measurement, repeated on this dataset: pair instances of the SAME asset
    whose observed launch conditions are closest, and see how far their outcomes
    diverge. The divergence surviving as observations converge is the irreducible
    spread -- the floor no point predictor can beat. Ours is 16.9 deg.
      high floor  -> the target is multimodal here too, and a point estimate is
                     structurally limited. Generative or best-of-K.
      low floor   -> outcomes are near-deterministic given the observation, and a
                     point estimate is the right tool. That would be a MATERIAL
                     difference from our dataset.
    Also counts near-identical pairs, which is what E19/E20 identified as the
    binding constraint on learning conditional uncertainty.

Q2  SHOULD WE KEEP THE GRAPH MODEL?
    The graph exists to exploit LOCAL geometry -- per-point neighbourhoods and
    contact detail. So: how much of the outcome is predictable from a handful of
    OBJECT-LEVEL numbers (velocity, spin, height, shape anisotropy, proximity)?
      object-level explains most of it -> a 2048-point graph is not where the
                     value is, and the design should move capacity elsewhere.
      object-level explains little     -> the outcome depends on detail only a
                     local model can see, and the graph is earning its keep.
    Also measures whether contact is spatially localised, since local message
    passing is only well-motivated if it is.

Q3  WHAT DOES DINO ACTUALLY CARRY?
    Regress the outcome from DINO features alone, from object-level kinematics
    alone, and from both. The comparison that matters is the third against the
    second: the point cloud ALREADY encodes shape, so DINO only earns its place if
    it adds beyond geometry. Reported with a partial correlation controlling for
    the geometric descriptor, the same control that validated E8 in E21.

All three use ground truth only; no model is loaded. Held out BY ASSET, because
the same asset appears in a median of 7 scenes and a scene-wise split would leak.
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np

DEG = 180.0 / np.pi
# Observation-distance bins, matching e8_outcome_divergence so the two are
# directly comparable.
DISTANCE_BINS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf)


def quaternion_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Relative rotation angle between two wxyz quaternions, in degrees."""
    dot = abs(float(np.dot(a, b)))
    return 2.0 * np.degrees(np.arccos(min(dot, 1.0)))


def describe_scene(path: str) -> list[dict]:
    """One record per object: observation descriptor, DINO, and outcome."""
    with h5py.File(path) as f:
        meta = json.loads(f.attrs["metadata_json"])
        world = f["coords_world"][:]                 # [T,N,3]
        local = f["coords_local"][:]                 # [N,3]
        oid = f["object_id"][:]
        quat = f["object_quaternions_wxyz"][:]       # [T,K,4]
        pos = f["object_positions"][:]               # [T,K,3]
        dino = f["dino_isolated"][:].astype(np.float32)
        dino_ok = f["dino_isolated_mask"][:]
        assets = [a.decode() if isinstance(a, bytes) else str(a)
                  for a in f["object_asset_id"][:]]
        scale = f["mesh_scale"][:]

    records = []
    ids = [int(i) for i in np.unique(oid) if i >= 0]
    centres = {i: world[:, oid == i].mean(1) for i in ids}
    radii = {}
    for i in ids:
        pts = local[oid == i]
        radii[i] = float(np.linalg.norm(pts - pts.mean(0), axis=-1).max())

    for i in ids:
        sel = oid == i
        radius = max(radii[i], 1e-6)
        centre = centres[i]
        # --- observation: what is knowable from the first two frames ---
        velocity = (centre[1] - centre[0]) / radius
        spin_axis = quat[1, i, 1:] - quat[0, i, 1:]
        spin = quaternion_angle(quat[0, i], quat[1, i])
        height = (world[0, sel, 2].min()) / radius
        # shape anisotropy: normalised covariance eigenvalues of the rest cloud
        pts = local[sel] - local[sel].mean(0)
        eig = np.linalg.eigvalsh(np.cov(pts.T))
        eig = np.sort(eig)[::-1] / max(eig.sum(), 1e-9)
        # proximity: nearest other-object surface at frame 0, and how many are near
        near = np.inf
        crowd = 0
        for j in ids:
            if j == i:
                continue
            d = np.linalg.norm(
                world[0, sel][:, None] - world[0, oid == j][None], axis=-1,
            ).min() / radius
            near = min(near, d)
            crowd += int(d < 3.0)
        descriptor = np.concatenate((
            velocity, spin_axis, [spin / 180.0], [height], eig,
            [min(near, 10.0)], [crowd], [np.log(max(scale[i], 1e-6))],
        )).astype(np.float64)

        # --- outcome: total and final rotation over the horizon ---
        total = quaternion_angle(quat[0, i], quat[-1, i])
        # per-frame rotation trajectory, for pairwise divergence
        traj = np.stack([quat[t, i] for t in range(quat.shape[0])])

        valid = sel & dino_ok
        feature = (dino[valid].mean(0) if valid.sum() >= 8
                   else np.zeros(dino.shape[1], dtype=np.float32))
        records.append({
            "asset": assets[i], "scene": meta["scene_id"],
            "descriptor": descriptor, "dino": feature,
            "total_rotation": total, "quat": traj,
            "points": int(sel.sum()), "radius": radius,
            "nearest_other": float(near),
        })
    return records


def ridge_holdout(x: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  alpha: float = 1.0, seed: int = 0) -> dict:
    """Ridge regression held out by group. Returns MAE and rank correlation."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    held = set(rng.choice(unique, max(1, len(unique) // 4), replace=False))
    test = np.array([g in held for g in groups])
    if test.sum() < 10 or (~test).sum() < 10:
        return {"mae": float("nan"), "spearman": float("nan"),
                "baseline_mae": float("nan")}
    xt, yt = x[~test], y[~test]
    mean, scale = xt.mean(0), xt.std(0)
    scale[scale < 1e-9] = 1.0
    xt = (xt - mean) / scale
    xv = (x[test] - mean) / scale
    xt = np.hstack([xt, np.ones((len(xt), 1))])
    xv = np.hstack([xv, np.ones((len(xv), 1))])
    identity = np.eye(xt.shape[1]); identity[-1, -1] = 0.0
    weights = np.linalg.solve(xt.T @ xt + alpha * identity, xt.T @ yt)
    prediction = xv @ weights
    truth = y[test]
    return {
        "mae": float(np.abs(prediction - truth).mean()),
        "baseline_mae": float(np.abs(truth - yt.mean()).mean()),
        "spearman": float(spearman(prediction, truth)),
        "held_out": int(test.sum()),
    }


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denominator = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denominator) if denominator > 0 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--output", required=True)
    parser.add_argument("--scenes", type=int, default=400)
    args = parser.parse_args()

    files = sorted(glob.glob(f"{args.root}/*.h5"))[: args.scenes]
    records = []
    for index, path in enumerate(files):
        records += describe_scene(path)
        if (index + 1) % 100 == 0:
            print(f"  {index+1}/{len(files)} scenes, {len(records)} objects",
                  flush=True)
    print(f"\n  {len(records)} object trajectories from {len(files)} scenes")

    descriptor = np.stack([r["descriptor"] for r in records])
    scale = descriptor.std(0); scale[scale < 1e-9] = 1.0
    for r, d in zip(records, descriptor / scale):
        r["normalised"] = d

    report = {"scenes": len(files), "objects": len(records)}

    # ---------------- Q1: is the target multimodal? ----------------
    print("\n" + "=" * 68)
    print("  Q1  IRREDUCIBLE SPREAD  (is a generative model warranted?)")
    print("=" * 68)
    by_asset = defaultdict(list)
    for r in records:
        by_asset[r["asset"]].append(r)
    bins = defaultdict(list)
    pair_count = 0
    for group in by_asset.values():
        for a, b in combinations(group, 2):
            gap = float(np.linalg.norm(a["normalised"] - b["normalised"]))
            divergence = float(np.mean([
                quaternion_angle(a["quat"][t], b["quat"][t])
                for t in range(len(a["quat"]))
            ]))
            label = next(f"{lo}-{hi}" for lo, hi in
                         zip(DISTANCE_BINS, DISTANCE_BINS[1:]) if lo <= gap < hi)
            bins[label].append(divergence)
            pair_count += 1
    # unrelated reference: different assets entirely
    stride = max(len(records) // 60, 1)
    reference = [
        float(np.mean([quaternion_angle(a["quat"][t], b["quat"][t])
                       for t in range(len(a["quat"]))]))
        for a, b in combinations(records[::stride], 2) if a["asset"] != b["asset"]
    ]
    print(f"  same-asset pairs: {pair_count}   distinct assets: {len(by_asset)}")
    print(f"\n  {'observation gap':>16} {'pairs':>7} {'outcome divergence':>20}")
    print(f"  {'-'*16} {'-'*7} {'-'*20}")
    q1 = {}
    for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
        label = f"{lo}-{hi}"
        values = bins.get(label, [])
        if not values:
            continue
        q1[label] = {"pairs": len(values), "divergence": float(np.mean(values))}
        print(f"  {label:>16} {len(values):>7} {np.mean(values):>19.1f}°")
    print(f"  {'different assets':>16} {len(reference):>7} "
          f"{np.mean(reference):>19.1f}°   <- unrelated reference")
    closest = next((v for k, v in q1.items() if v["pairs"] >= 20), None)
    report["q1_bins"] = q1
    report["q1_unrelated_reference"] = float(np.mean(reference))
    report["q1_intercept"] = closest["divergence"] if closest else None
    report["q1_instances_per_asset"] = float(
        np.mean([len(v) for v in by_asset.values()])
    )

    # ---------------- Q2: is local structure needed? ----------------
    print("\n" + "=" * 68)
    print("  Q2  OBJECT-LEVEL CEILING  (should we keep the graph model?)")
    print("=" * 68)
    y = np.array([r["total_rotation"] for r in records])
    groups = np.array([r["asset"] for r in records])
    kinematic = ridge_holdout(descriptor, y, groups)
    print(f"  predicting total rotation from {descriptor.shape[1]} object-level numbers")
    print(f"    held-out objects        : {kinematic['held_out']}")
    print(f"    predict-the-mean MAE    : {kinematic['baseline_mae']:.1f}°")
    print(f"    object-level ridge MAE  : {kinematic['mae']:.1f}°")
    print(f"    rank correlation        : {kinematic['spearman']:+.3f}")
    report["q2_object_level"] = kinematic

    # how localised is contact? fraction of an object's points near another object
    involved = []
    for path in files[:40]:
        with h5py.File(path) as f:
            world = f["coords_world"][:]; oid = f["object_id"][:]
            ids = [int(i) for i in np.unique(oid) if i >= 0]
            rad = {i: float(np.linalg.norm(
                world[0, oid == i] - world[0, oid == i].mean(0), axis=-1).max())
                for i in ids}
            for i in ids:
                a = world[:, oid == i]
                best = 0.0
                for j in ids:
                    if j == i:
                        continue
                    b = world[:, oid == j]
                    for t in range(world.shape[0]):
                        d = np.linalg.norm(a[t][:, None] - b[t][None],
                                           axis=-1).min(1)
                        frac = (d < 0.10 * rad[i]).mean()
                        best = max(best, frac)
                involved.append(best)
    involved = np.array(involved)
    touching = involved[involved > 0]
    print(f"\n  contact locality, over {len(involved)} objects:")
    print(f"    objects that ever touch another : {100*(involved>0).mean():.0f}%")
    if len(touching):
        print(f"    of those, peak fraction of their own points in contact:")
        print(f"      median {np.median(touching):.1%}   90th pct {np.percentile(touching,90):.1%}")
    report["q2_contact_fraction_median"] = (
        float(np.median(touching)) if len(touching) else None
    )

    # ---------------- Q3: what does DINO carry? ----------------
    print("\n" + "=" * 68)
    print("  Q3  DINO  (does it add anything beyond geometry?)")
    print("=" * 68)
    dino = np.stack([r["dino"] for r in records]).astype(np.float64)
    keep = np.linalg.norm(dino, axis=1) > 0
    print(f"  objects with valid DINO: {keep.sum()} / {len(records)}")
    dino_only = ridge_holdout(dino[keep], y[keep], groups[keep], alpha=10.0)
    kin_only = ridge_holdout(descriptor[keep], y[keep], groups[keep])
    both = ridge_holdout(
        np.hstack([descriptor[keep], dino[keep]]), y[keep], groups[keep], alpha=10.0,
    )
    print(f"\n  {'features':>28} {'MAE':>8} {'rank corr':>11}")
    print(f"  {'-'*28} {'-'*8} {'-'*11}")
    print(f"  {'predict the mean':>28} {kin_only['baseline_mae']:>7.1f}° {'—':>11}")
    print(f"  {'object-level kinematics':>28} {kin_only['mae']:>7.1f}° {kin_only['spearman']:>+11.3f}")
    print(f"  {'DINO only (384-d)':>28} {dino_only['mae']:>7.1f}° {dino_only['spearman']:>+11.3f}")
    print(f"  {'both':>28} {both['mae']:>7.1f}° {both['spearman']:>+11.3f}")
    report["q3"] = {"dino_only": dino_only, "kinematics_only": kin_only,
                    "both": both}

    # Does DINO distance track outcome divergence, controlling for the
    # observation gap? Same control structure as E21.
    pairs_d, pairs_o, pairs_y, pairs_bin = [], [], [], []
    subset = [r for r, k in zip(records, keep) if k]
    rng = np.random.default_rng(0)
    sampled = [
        (subset[i], subset[j]) for i, j in
        rng.integers(0, len(subset), size=(120000, 2)) if i != j
    ]
    for a, b in sampled:
        if a["asset"] == b["asset"]:
            continue
        gap = float(np.linalg.norm(a["normalised"] - b["normalised"]))
        if gap > 2.0:
            continue
        da = a["dino"] / max(np.linalg.norm(a["dino"]), 1e-9)
        db = b["dino"] / max(np.linalg.norm(b["dino"]), 1e-9)
        pairs_d.append(1.0 - float(da @ db))
        pairs_o.append(gap)
        pairs_y.append(float(np.mean([
            quaternion_angle(a["quat"][t], b["quat"][t])
            for t in range(len(a["quat"]))
        ])))
        pairs_bin.append(next(f"{lo}-{hi}" for lo, hi in
                              zip(DISTANCE_BINS, DISTANCE_BINS[1:]) if lo <= gap < hi))
    pairs_d = np.array(pairs_d); pairs_y = np.array(pairs_y)
    raw = spearman(pairs_d, pairs_y)
    # residualise within observation-gap bins so the gap cannot drive it
    rx, ry = [], []
    for label in set(pairs_bin):
        idx = [i for i, b in enumerate(pairs_bin) if b == label]
        if len(idx) < 10:
            continue
        rx += list(pairs_d[idx] - pairs_d[idx].mean())
        ry += list(pairs_y[idx] - pairs_y[idx].mean())
    partial = spearman(np.array(rx), np.array(ry))
    print(f"\n  DINO dissimilarity vs outcome divergence, {len(pairs_d)} cross-asset pairs")
    print(f"    raw                              {raw:+.3f}")
    print(f"    partial, observation gap held fixed {partial:+.3f}")
    report["q3_dino_divergence_raw"] = raw
    report["q3_dino_divergence_partial"] = partial

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(f"\n  wrote {args.output}\n")


if __name__ == "__main__":
    main()
