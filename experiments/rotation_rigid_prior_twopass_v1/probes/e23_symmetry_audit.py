#!/usr/bin/env python3
"""E23: is our rotation error partly penalising the model for being right?

THE ASSUMPTION NOBODY HAS AUDITED
Every rotation number in this project is a geodesic distance between labelled
point clouds. But many objects are approximately symmetric: rotate a box 90 deg
about its axis and the SHAPE is indistinguishable, while every labelled point has
moved. Our metric calls that 90 deg of error.

If that is happening at scale, three things follow:

  * E8's 16.9 deg "irreducible spread" is overstated -- part of it is which
    symmetric copy occurred, which is chaotic and unpredictable but also
    physically irrelevant;
  * the plateau is partly a floor imposed by the METRIC, which would explain why
    no intervention moved it;
  * the impossible-balance resting poses could be the average of two SYMMETRY
    COPIES rather than of two genuinely different outcomes.

A hint already in the data: E8 measured divergence at 2.0 deg before contact and
18.6 deg after -- a 9x jump. Before contact the object tumbles freely and there is
no resting pose to be ambiguous about; after contact it has settled onto a face,
exactly when symmetry ambiguity would appear.

WHAT THIS MEASURES
  1. Each object's approximate symmetry group, from its own point cloud.
  2. E8's pairing, recomputed with a symmetry-aware distance. Does the intercept
     fall?
  3. The trained model's error, standard vs symmetry-aware. Is our 42 deg
     overstated?

Symmetry-aware distance is standard in 6D pose estimation -- the BOP benchmark's
metrics have handled object symmetry for years. This project never adopted it.

CONVENTION
The project composes as p' = p @ R. A symmetry g satisfies shape @ g ~= shape as a
SET, so shape @ (g @ R) ~= shape @ R: the equivalence class of R is {g @ R}. Hence
    d_sym(A, B) = min over g in G of geodesic(A, g @ B).

Ground truth plus optionally one checkpoint. Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from .e8_outcome_divergence import DISTANCE_BINS, describe
from .e15_mixture_head import build, to_device

DEG = 180.0 / torch.pi
# Rotation orders worth testing about each principal axis. Covers boxes (2,4),
# prisms (3,6), and a fine sweep that catches near-continuous symmetry.
ORDERS = (2, 3, 4, 5, 6, 8, 12, 16, 24)
# Continuous-symmetry test: the profile never changes by more than this fraction
# of its own directional variation, at any rotation angle.
TOLERANCE = 0.5


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Row-vector convention rotation matrix."""
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    column = c * np.eye(3) + s * cross + (1 - c) * np.outer(axis, axis)
    return column.T


def sphere_directions(count: int = 300) -> np.ndarray:
    """Roughly uniform directions on the sphere (Fibonacci lattice)."""
    index = np.arange(count) + 0.5
    phi = np.arccos(1 - 2 * index / count)
    theta = np.pi * (1 + 5 ** 0.5) * index
    return np.stack((np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)), -1)


def radial_profile(points: np.ndarray, directions: np.ndarray,
                   half_angle: float = 0.35) -> np.ndarray:
    """Mean radius of the surface in each sampled direction.

    WHY NOT CHAMFER DISTANCE
    A first version tested symmetry by Chamfer distance between the cloud and its
    rotated copy. That is invalid: a densely sampled CLOSED surface still lies
    near itself under any rotation, because rotated points slide along the surface
    to a different neighbour. Validation caught it -- an irregular blob came back
    with a 35-element symmetry group and a sphere with 4.

    The radial profile fixes this. For a star-shaped object the radius as a
    function of direction determines the shape, so a genuine symmetry must leave
    that function invariant, while sliding along the surface changes it.
    """
    norms = np.linalg.norm(points, axis=-1)
    keep = norms > 1e-9
    unit = points[keep] / norms[keep, None]
    radius = norms[keep]
    cosine = unit @ directions.T                       # [n, d]
    inside = cosine >= math.cos(half_angle)
    counts = inside.sum(0)
    profile = np.where(
        counts > 0, (radius[:, None] * inside).sum(0) / np.maximum(counts, 1),
        np.nan,
    )
    return profile


def detect_symmetry(points: np.ndarray, tolerance: float = TOLERANCE,
                    max_points: int = 500, axis_count: int = 16,
                    angle_step: float = 7.5,
                    depth: float = 0.6) -> tuple[list[np.ndarray], dict]:
    """Approximate rotational symmetry group of a point cloud.

    METHOD, AND TWO EARLIER VERSIONS THAT WERE WRONG
    Validation on shapes with known answers caught both:

      1. Chamfer distance between the cloud and its rotated copy. Invalid: a
         densely sampled closed surface lies near itself under ANY rotation
         because points slide along it. An irregular blob scored a 35-element
         group.
      2. Radial-profile difference below an absolute threshold, testing rotation
         orders in increasing sequence and accepting the first that passed. Also
         invalid, for a subtler reason: higher order means smaller angle, and a
         small rotation always looks near-symmetric on a smooth shape. The blob
         came back 16-fold. It also missed a cube entirely, because a uniformly
         sampled cube has an isotropic covariance, so its principal axes are
         numerically arbitrary rather than aligned with its faces.

    What works is to look for STRUCTURE in the angular self-difference curve. For
    each candidate axis, sweep the full rotation range and record how much the
    radial profile changes. A genuine n-fold symmetry produces deep local minima
    at multiples of 2*pi/n, clearly below the background level; a smooth
    asymmetric shape produces a curve that rises and plateaus with no such minima.
    Candidate axes include well-spread directions, not only principal axes, so a
    degenerate covariance cannot hide a real symmetry axis.
    """
    if len(points) > max_points:
        index = np.linspace(0, len(points) - 1, max_points).astype(int)
        points = points[index]
    points = points - points.mean(0)
    scale = max(float(np.linalg.norm(points, axis=-1).mean()), 1e-9)

    directions = sphere_directions(240)
    profile = radial_profile(points, directions)
    covered = ~np.isnan(profile)
    if covered.sum() < 40:
        return [np.eye(3)], {"group_size": 1, "generators": [],
                             "reason": "insufficient directional coverage"}

    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points.T))
    candidates = [eigenvectors[:, i] for i in range(3)]
    candidates += list(sphere_directions(axis_count))

    # Sweep the full circle: a 4-fold symmetry has minima at 90, 180 and 270.
    angles = np.arange(angle_step, 360.0, angle_step)
    base_spread = float(np.nanstd(profile))
    group = [np.eye(3)]
    found = []
    for which, axis in enumerate(candidates):
        difference = []
        for angle in angles:
            rotated = radial_profile(
                points, directions @ axis_angle_matrix(axis, math.radians(angle)),
            )
            both = covered & ~np.isnan(rotated)
            difference.append(
                float(np.abs(profile[both] - rotated[both]).mean())
                if both.sum() >= 40 else np.nan
            )
        difference = np.array(difference)
        if np.isnan(difference).sum() > len(difference) // 4 or base_spread < 1e-9:
            continue

        # (a) Near-continuous: the profile barely changes at ANY angle, so the
        #     shape is a solid of revolution about this axis.
        if np.nanmax(difference) < tolerance * base_spread:
            order = 24
            for power in range(1, order):
                group.append(axis_angle_matrix(axis, 2 * math.pi * power / order))
            found.append({"axis": which, "order": order, "kind": "continuous",
                          "max_difference_over_spread":
                              float(np.nanmax(difference) / base_spread)})
            break

        # (b) Discrete: a genuine n-fold symmetry shows a LOCAL MINIMUM whose
        #     depth distinguishes it from "small rotations look similar", which
        #     produces a monotone curve with no interior minimum at all.
        chosen = None
        for index in range(1, len(difference) - 1):
            left, here, right = difference[index - 1:index + 2]
            if np.isnan([left, here, right]).any():
                continue
            neighbour = 0.5 * (left + right)
            if here < left and here < right and here < depth * neighbour:
                chosen = index
                break
        if chosen is None:
            continue
        angle = float(angles[chosen])
        order = int(round(360.0 / angle))
        if order < 2 or order > 24 or abs(360.0 / order - angle) > angle_step:
            continue
        for power in range(1, order):
            group.append(axis_angle_matrix(axis, 2 * math.pi * power / order))
        found.append({
            "axis": which, "order": order, "kind": "discrete",
            "depth_ratio": float(difference[chosen]
                                 / (0.5 * (difference[chosen-1] + difference[chosen+1]))),
        })
        if order >= 12:
            break
    return group, {
        "generators": found,
        "group_size": len(group),
        "scale": scale,
    }


def symmetric_distance(a: torch.Tensor, b: torch.Tensor,
                       group: list[np.ndarray]) -> torch.Tensor:
    """min over g of geodesic(a, g @ b). Shapes broadcast as rotation_geodesic."""
    if len(group) <= 1:
        return rotation_geodesic(a, b)
    best = None
    for element in group:
        g = torch.as_tensor(element, device=b.device, dtype=b.dtype)
        candidate = rotation_geodesic(a, torch.einsum("ij,...jk->...ik", g, b))
        best = candidate if best is None else torch.minimum(best, candidate)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--checkpoint", default=None,
                        help="single-head checkpoint; adds the model-error audit")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="both",
                        choices=("validation", "train", "both"))
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    splits = ("train", "validation") if args.split == "both" else (args.split,)

    # ---- 1. symmetry group per object -------------------------------------
    print("  detecting symmetry groups ...", flush=True)
    groups, reports, uid_split = {}, {}, {}
    for split in splits:
        pool = dataset(args.dataset, manifest, split, families=("rigid",),
                       seed=args.seed)
        seen = set()
        for index in range(len(pool)):
            row = pool.rows[index]
            uid = row["uid"]
            if uid in seen:
                continue
            seen.add(uid)
            sample = pool[index]
            cloud = sample["reference"][sample["input_mask"]].numpy()
            group, report = detect_symmetry(cloud, args.tolerance)
            groups[uid] = group
            reports[uid] = report
            uid_split[uid] = split
        print(f"    {split}: {len(seen)} objects", flush=True)

    sizes = np.array([len(g) for g in groups.values()])
    print(f"\n  {len(groups)} objects")
    print(f"  symmetry group size : 1 (none) for {(sizes==1).sum()} "
          f"({100*(sizes==1).mean():.0f}%)")
    for size in sorted(set(sizes.tolist())):
        if size == 1:
            continue
        print(f"                        {size:>2} for {(sizes==size).sum()} objects")
    symmetric = [u for u, g in groups.items() if len(g) > 1]
    print(f"  objects with ANY symmetry: {len(symmetric)} "
          f"({100*len(symmetric)/max(len(groups),1):.0f}%)")

    # ---- 2. E8's pairing, with and without symmetry -----------------------
    print("\n  recomputing E8 divergence ...", flush=True)
    records = []
    for split in splits:
        pool = dataset(args.dataset, manifest, split, families=("rigid",),
                       seed=args.seed)
        for index in range(len(pool)):
            record = describe(pool[index])
            record["split"] = split
            records.append(record)
    stacked = torch.stack([r["descriptor"] for r in records])
    scale = stacked.std(0).clamp_min(1e-6)
    for record in records:
        record["descriptor"] = record["descriptor"] / scale

    grouped = defaultdict(list)
    for record in records:
        grouped[(record["uid"], record["environment"], record["split"])].append(record)

    bins = defaultdict(lambda: {"plain": [], "symmetric": [], "pairs": 0})
    for key, members in grouped.items():
        group = groups.get(key[0], [np.eye(3)])
        for a, b in combinations(members, 2):
            gap = float(torch.linalg.vector_norm(a["descriptor"] - b["descriptor"]))
            valid = a["valid"] & b["valid"]
            if not bool(valid.any()):
                continue
            label = next(f"{lo}-{hi}" for lo, hi in
                         zip(DISTANCE_BINS, DISTANCE_BINS[1:]) if lo <= gap < hi)
            plain = rotation_geodesic(a["rotation"], b["rotation"]) * DEG
            aware = symmetric_distance(
                a["rotation"], b["rotation"], group,
            ) * DEG
            entry = bins[label]
            entry["plain"].append(float(plain[valid].mean()))
            entry["symmetric"].append(float(aware[valid].mean()))
            entry["pairs"] += 1

    print(f"\n  {'observation gap':>16} {'pairs':>7} {'plain':>9} "
          f"{'symmetry-aware':>15} {'change':>8}")
    print(f"  {'-'*16} {'-'*7} {'-'*9} {'-'*15} {'-'*8}")
    curve = {}
    for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
        label = f"{lo}-{hi}"
        entry = bins.get(label)
        if not entry or not entry["plain"]:
            continue
        plain = float(np.mean(entry["plain"]))
        aware = float(np.mean(entry["symmetric"]))
        curve[label] = {"pairs": entry["pairs"], "plain": plain,
                        "symmetric": aware}
        print(f"  {label:>16} {entry['pairs']:>7} {plain:>8.1f}° "
              f"{aware:>14.1f}° {aware-plain:>+7.1f}°")

    closest = next((v for v in curve.values() if v["pairs"] >= 20), None)

    # ---- 3. the model's own error, with and without symmetry --------------
    model_audit = None
    if args.checkpoint:
        print("\n  auditing model error ...", flush=True)
        device = torch.device(args.device)
        config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
        state = torch.load(args.checkpoint, map_location=device,
                           weights_only=False)
        seed_all(args.seed)
        model = build(config, device, int(state.get("heads", 1)),
                      config.model.blocks, "kabsch")
        model.load_state_dict(state["model"], strict=True)
        model.gradient_checkpointing = False
        model.eval()
        pool = dataset(args.dataset, manifest, "validation",
                       families=("rigid",), seed=args.seed)
        plain_total = aware_total = 0.0
        symmetric_only_plain = symmetric_only_aware = 0.0
        scored = symmetric_scored = 0
        with torch.no_grad():
            for index in range(len(pool)):
                uid = pool.rows[index]["uid"]
                group = groups.get(uid, [np.eye(3)])
                batch = to_device(pool[index], device)
                targets, _ = targets_and_stages(batch)
                output = model(**model_inputs(batch))
                valid = targets.valid_rotation & batch["target_mask"].any(2)
                if not bool(valid.any()):
                    continue
                divisor = valid.sum().clamp_min(1)
                plain = float(
                    (rotation_geodesic(output.rotation, targets.rotation)
                     * DEG * valid).sum() / divisor
                )
                aware = float(
                    (symmetric_distance(output.rotation, targets.rotation, group)
                     * DEG * valid).sum() / divisor
                )
                plain_total += plain
                aware_total += aware
                scored += 1
                if len(group) > 1:
                    symmetric_only_plain += plain
                    symmetric_only_aware += aware
                    symmetric_scored += 1
        model_audit = {
            "episodes": scored,
            "plain_degrees": plain_total / max(scored, 1),
            "symmetric_degrees": aware_total / max(scored, 1),
            "symmetric_objects_episodes": symmetric_scored,
            "symmetric_objects_plain": symmetric_only_plain / max(symmetric_scored, 1),
            "symmetric_objects_aware": symmetric_only_aware / max(symmetric_scored, 1),
        }
        print(f"    all {scored} episodes    : plain "
              f"{model_audit['plain_degrees']:.2f}°  symmetry-aware "
              f"{model_audit['symmetric_degrees']:.2f}°")
        if symmetric_scored:
            print(f"    the {symmetric_scored} with symmetry: plain "
                  f"{model_audit['symmetric_objects_plain']:.2f}°  symmetry-aware "
                  f"{model_audit['symmetric_objects_aware']:.2f}°")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e23_symmetry_audit",
        "tolerance": args.tolerance,
        "objects": len(groups),
        "group_sizes": {str(k): int((sizes == k).sum()) for k in sorted(set(sizes.tolist()))},
        "any_symmetry_fraction": len(symmetric) / max(len(groups), 1),
        "divergence": curve,
        "model_audit": model_audit,
        "per_object": {u: reports[u] for u in list(reports)[:40]},
        "sealed_test_used": False,
    }, indent=2, default=float) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    if closest is None:
        print("    too few near pairs to judge the intercept.")
    else:
        drop = closest["plain"] - closest["symmetric"]
        print(f"    E8 intercept: {closest['plain']:.1f}° plain -> "
              f"{closest['symmetric']:.1f}° symmetry-aware ({-drop:+.1f}°)")
        if drop > 3.0:
            print("    SYMMETRY MATTERS. A meaningful part of the 'irreducible")
            print("    spread' is which symmetric copy occurred, not physics. The")
            print("    metric has been penalising physically correct predictions,")
            print("    every rotation number here is inflated, and a symmetry-aware")
            print("    loss is the next thing to build.")
        elif drop > 1.0:
            print("    SMALL BUT REAL. Worth a caveat and a symmetry-aware metric in")
            print("    the write-up; does not overturn the diagnosis.")
        else:
            print("    NOT A FACTOR. The irreducible spread survives a symmetry-aware")
            print("    distance, so it is genuine physical unpredictability and the")
            print("    diagnosis is confirmed against a serious alternative.")
    if model_audit:
        inflation = (model_audit["plain_degrees"]
                     - model_audit["symmetric_degrees"])
        print(f"\n    model error: {model_audit['plain_degrees']:.2f}° plain -> "
              f"{model_audit['symmetric_degrees']:.2f}° symmetry-aware "
              f"({-inflation:+.2f}°)")
        if inflation > 2.0:
            print("    So the reported error overstates what the model gets wrong,")
            print("    and the plateau is partly a floor imposed by the metric.")


if __name__ == "__main__":
    main()
