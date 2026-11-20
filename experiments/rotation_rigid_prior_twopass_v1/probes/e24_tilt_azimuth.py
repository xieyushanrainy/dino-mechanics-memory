#!/usr/bin/env python3
"""E24 (stage A): is the rotation error dominated by a degree of freedom that is
inherently unpredictable?

THE HYPOTHESIS
Rotation about the gravity axis -- AZIMUTH -- may be near-uniformly unpredictable,
while TILT (how far the object's axis leans from vertical) is quite predictable.
E1 found roughly half the error budget is axis rather than magnitude, but nobody
decomposed it relative to gravity.

If azimuth is unpredictable, we have been forcing the model to fit noise, and that
noise pollutes the gradients for the parts it could learn. The fix is immediate:
predict tilt as a point estimate and azimuth as a distribution, or stop penalising
azimuth at all.

WHY THIS IS A MEASUREMENT THAT GATES A BUILD
It decides the loss for the stable-pose classifier in stage B. If azimuth is
uniform, that head should predict a discrete resting face plus a *distribution*
over azimuth, not a single angle.

THE DECOMPOSITION, AND A FIRST VERSION THAT WAS BLIND
Validation caught the first attempt: it tracked where the object's body-up axis
lands, giving tilt from the angle to world up and azimuth from the heading of the
projection. That is blind to exactly the degree of freedom under test -- a pure
spin about the vertical does not move the body-up axis at all, so it registered as
tilt 0, azimuth undefined.

What works is to decompose the ERROR rather than the pose. The difference between
two rotations is itself a rotation by angle theta about some axis n. Split theta by
where that axis points:

    heading error = theta * |n . up|          (rotation about gravity)
    tilt error    = theta * |n_horizontal|    (rotation that changes which way is down)

Pythagorean by construction, so the two components add up to the full error, and a
pure spin about the vertical correctly appears entirely as heading.

Measured three ways:
  1. irreducible spread of each component, using E8's pairing -- what is knowable
     at all from the observation;
  2. the trained model's error in each component -- what it currently gets;
  3. how uniform the azimuth distribution is -- if near-uniform given the
     observation, no model can do better than chance on it.

Ground truth plus one checkpoint. Sealed test is never touched.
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

DEG = 180.0 / math.pi
UP = np.array([0.0, 0.0, 1.0])


def split_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Decompose the rotation taking `a` to `b` into (full, heading, tilt) degrees.

    Returns the total angle and its projection onto rotation-about-gravity versus
    rotation-that-changes-which-way-is-down.
    """
    relative = a.T @ b
    trace = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    theta = math.acos(trace)
    if theta < 1e-6:
        return 0.0, 0.0, 0.0
    # Axis from the antisymmetric part; stable away from theta = pi.
    axis = np.array([relative[2, 1] - relative[1, 2],
                     relative[0, 2] - relative[2, 0],
                     relative[1, 0] - relative[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-8:
        # theta near pi: recover the axis from the symmetric part instead.
        values, vectors = np.linalg.eigh((relative + relative.T) / 2.0)
        axis = vectors[:, int(np.argmax(values))]
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    vertical = abs(float(axis @ UP))
    horizontal = math.sqrt(max(1.0 - vertical ** 2, 0.0))
    degrees = math.degrees(theta)
    return degrees, degrees * vertical, degrees * horizontal


def split_trajectory(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Per-frame (full, heading, tilt) for two rotation trajectories. [T,3]."""
    first = a.detach().cpu().numpy()
    second = b.detach().cpu().numpy()
    return np.array([split_error(first[i], second[i]) for i in range(len(first))])


def circular_uniformity(values: np.ndarray) -> float:
    """Resultant length of a set of headings: 0 = uniform, 1 = concentrated."""
    usable = values[~np.isnan(values)]
    if len(usable) < 3:
        return float("nan")
    radians = np.radians(usable)
    return float(np.hypot(np.cos(radians).mean(), np.sin(radians).mean()))


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rest-window", type=int, default=10)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    report: dict = {"probe": "e24_tilt_azimuth", "sealed_test_used": False}

    # ---- 1. irreducible spread of each component (E8's pairing) -----------
    print("  describing episodes ...", flush=True)
    records = []
    for split in ("train", "validation"):
        pool = dataset(args.dataset, manifest, split, families=("rigid",),
                       seed=args.seed)
        for index in range(len(pool)):
            record = describe(pool[index])
            record["split"] = split
            records.append(record)
    scale = torch.stack([r["descriptor"] for r in records]).std(0).clamp_min(1e-6)
    for record in records:
        record["descriptor"] = record["descriptor"] / scale

    grouped = defaultdict(list)
    for record in records:
        grouped[(record["uid"], record["environment"], record["split"])].append(record)

    bins = defaultdict(lambda: {"full": [], "tilt": [], "azimuth": [], "n": 0})
    for members in grouped.values():
        for a, b in combinations(members, 2):
            gap = float(torch.linalg.vector_norm(a["descriptor"] - b["descriptor"]))
            valid = (a["valid"] & b["valid"]).numpy()
            if not valid.any():
                continue
            label = next(f"{lo}-{hi}" for lo, hi in
                         zip(DISTANCE_BINS, DISTANCE_BINS[1:]) if lo <= gap < hi)
            parts = split_trajectory(a["rotation"], b["rotation"])[valid]
            entry = bins[label]
            entry["full"].append(float(parts[:, 0].mean()))
            entry["azimuth"].append(float(parts[:, 1].mean()))
            entry["tilt"].append(float(parts[:, 2].mean()))
            entry["n"] += 1

    print(f"\n  IRREDUCIBLE SPREAD, decomposed  (what is knowable at all)")
    print(f"  {'observation gap':>16} {'pairs':>7} {'full':>8} {'tilt':>8} {'heading':>9}")
    print(f"  {'-'*16} {'-'*7} {'-'*8} {'-'*8} {'-'*9}")
    spread = {}
    for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
        label = f"{lo}-{hi}"
        entry = bins.get(label)
        if not entry or not entry["full"]:
            continue
        # Bootstrap the bin means. The nearest-pair bin is the thinnest in the
        # table and the whole tilt-versus-heading reading rests on it, so the
        # interval belongs next to the point estimate rather than in a footnote.
        def interval(values):
            if len(values) < 8:
                return [float("nan"), float("nan")]
            draws = np.random.default_rng(args.seed).choice(
                np.asarray(values), size=(1000, len(values)), replace=True,
            ).mean(1)
            return [float(np.percentile(draws, 2.5)),
                    float(np.percentile(draws, 97.5))]

        row = {
            "pairs": entry["n"],
            "full": float(np.mean(entry["full"])),
            "tilt": float(np.mean(entry["tilt"])),
            "azimuth": float(np.mean(entry["azimuth"])) if entry["azimuth"] else float("nan"),
            "tilt_ci": interval(entry["tilt"]),
            "azimuth_ci": interval(entry["azimuth"]),
        }
        spread[label] = row
        print(f"  {label:>16} {row['pairs']:>7} {row['full']:>7.1f}° "
              f"{row['tilt']:>7.1f}° {row['azimuth']:>8.1f}°"
              f"   tilt 95% [{row['tilt_ci'][0]:.1f}, {row['tilt_ci'][1]:.1f}]"
              f"  heading 95% [{row['azimuth_ci'][0]:.1f}, {row['azimuth_ci'][1]:.1f}]")
    report["irreducible_spread"] = spread

    # A random pair of headings differs by 90 deg on average; that is the
    # unpredictable ceiling for azimuth and the reference this is read against.
    print(f"\n  heading = rotation about gravity; tilt = rotation that changes "
          f"which way is down.")
    print(f"  The two are orthogonal components of the same error, so "
          f"tilt^2 + heading^2 ~ full^2.")

    # ---- 2. the trained model's error, decomposed -------------------------
    if args.checkpoint:
        print("\n  scoring the model ...", flush=True)
        device = torch.device(args.device)
        config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
        state = torch.load(args.checkpoint, map_location=device, weights_only=False)
        seed_all(args.seed)
        model = build(config, device, int(state.get("heads", 1)),
                      config.model.blocks, "kabsch")
        model.load_state_dict(state["model"], strict=True)
        model.gradient_checkpointing = False
        model.eval()
        pool = dataset(args.dataset, manifest, "validation", families=("rigid",),
                       seed=args.seed)
        totals = defaultdict(float)
        counts = defaultdict(int)
        azimuth_truth, azimuth_error = [], []
        with torch.no_grad():
            for index in range(len(pool)):
                batch = to_device(pool[index], device)
                targets, _ = targets_and_stages(batch)
                output = model(**model_inputs(batch))
                valid = (targets.valid_rotation
                         & batch["target_mask"].any(2))[0].cpu().numpy()
                if not valid.any():
                    continue
                frames = output.rotation.shape[1]
                window = np.zeros(frames, dtype=bool)
                window[max(frames - args.rest_window, 0):] = True
                parts = split_trajectory(output.rotation[0], targets.rotation[0])
                for name, mask in (("all", valid), ("rest", valid & window)):
                    if not mask.any():
                        continue
                    totals[f"{name}_full"] += float(parts[mask, 0].mean())
                    totals[f"{name}_azimuth"] += float(parts[mask, 1].mean())
                    totals[f"{name}_tilt"] += float(parts[mask, 2].mean())
                    counts[name] += 1
                    counts[f"{name}_azimuth_n"] += 1
                # How concentrated is the TRUE resting heading, across episodes?
                rest = valid & window
                truth = targets.rotation[0].cpu().numpy()
                for index_frame in np.nonzero(rest)[0]:
                    landed = UP @ truth[index_frame]
                    if math.hypot(landed[0], landed[1]) > 1e-3:
                        azimuth_truth.append(
                            math.degrees(math.atan2(landed[1], landed[0]))
                        )
        audit = {}
        print(f"\n  MODEL ERROR, decomposed")
        print(f"  {'window':>10} {'full':>8} {'tilt':>8} {'heading':>9}")
        print(f"  {'-'*10} {'-'*8} {'-'*8} {'-'*9}")
        for name in ("all", "rest"):
            if not counts[name]:
                continue
            row = {
                "full": totals[f"{name}_full"] / counts[name],
                "tilt": totals[f"{name}_tilt"] / counts[name],
                "azimuth": (totals[f"{name}_azimuth"]
                            / max(counts[f"{name}_azimuth_n"], 1)),
            }
            audit[name] = row
            print(f"  {name:>10} {row['full']:>7.2f}° {row['tilt']:>7.2f}° "
                  f"{row['azimuth']:>8.2f}°")
        report["model_error"] = audit
        report["resting_azimuth_concentration"] = circular_uniformity(
            np.array(azimuth_truth)
        )
        print(f"\n  resting azimuth concentration (0 = uniform, 1 = fixed): "
              f"{report['resting_azimuth_concentration']:.3f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    closest = next((v for v in spread.values() if v["pairs"] >= 20), None)
    if closest is None:
        print("    too few near pairs.")
        return
    share = closest["azimuth"] / max(closest["full"], 1e-9)
    print(f"    irreducible spread at near-identical observations: "
          f"{closest['full']:.1f}° total")
    print(f"      tilt    {closest['tilt']:.1f}°")
    print(f"      heading {closest['azimuth']:.1f}°   ({share:.0%} of it)")
    model = report.get("model_error", {}).get("rest")
    if model:
        model_share = model["azimuth"] / max(model["full"], 1e-9)
        print(f"    model error at rest: {model['full']:.1f}° total, "
              f"heading {model['azimuth']:.1f}° ({model_share:.0%})")
    if share > 0.6:
        print("\n    HEADING DOMINATES the irreducible spread. Rotation about gravity")
        print("    is largely unknowable from the observation, so the model is being")
        print("    trained to fit noise in that degree of freedom -- which pollutes")
        print("    the gradients for tilt, the part it could learn. Predict tilt as a")
        print("    point estimate and heading as a distribution, or drop heading from")
        print("    the loss. This also sets the stage-B classifier's output space.")
    elif share > 0.4:
        print("\n    Heading carries a substantial share. Worth down-weighting in the")
        print("    loss rather than removing.")
    else:
        print("\n    Tilt dominates. The error is NOT concentrated in an unlearnable")
        print("    degree of freedom, and this angle is closed -- stage B should")
        print("    predict a full pose rather than splitting the DOF.")


if __name__ == "__main__":
    main()
