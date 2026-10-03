#!/usr/bin/env python3
"""E23: does our rotation error penalise poses that are physically equivalent?

THE QUESTION
Every rotation number in this project is a geodesic distance between labelled
point clouds. Rotate a symmetric object by 90 deg and the SHAPE is
indistinguishable while every labelled point has moved -- our metric calls that
90 deg of error. If that happens at scale, the plateau is partly a floor imposed
by the metric, which would explain why no intervention moved it.

WHY THIS DOES NOT DETECT SYMMETRY
A first version tried to estimate each object's symmetry group from its point
cloud and then minimise the rotation distance over that group. Four attempts
failed validation on shapes with known answers:

  1. Chamfer distance between a cloud and its rotated copy -- invalid, because a
     densely sampled closed surface lies near itself under ANY rotation as points
     slide along it. An irregular blob scored a 35-element group.
  2. Radial-profile difference under an absolute threshold, testing orders in
     increasing sequence -- invalid, because higher order means smaller angle and
     small rotations always look near-symmetric. Blob came back 16-fold, and a
     cube was missed entirely because a uniformly sampled cube has isotropic
     covariance, so its principal axes are numerically arbitrary.
  3. Requiring a local minimum in the angular self-difference curve -- rejected
     everything, including genuine spheres.
  4. Local minimum with a depth criterion plus a continuous-symmetry branch --
     3 of 6 validation shapes correct. Still wrong half the time.

Approximate symmetry detection from a sampled cloud is a hard geometry problem,
and a detector that is 50% wrong would make the audit worthless.

WHAT THIS DOES INSTEAD
Compare the SURFACES, not the poses. If a predicted pose is a symmetry copy of
the truth, the two point clouds coincide, so a set-to-set distance is near zero
while the rotation geodesic is large. That is symmetry-invariant by construction
and needs no group at all -- it is what the BOP 6D-pose benchmark does with its
maximum-symmetry-aware surface distances.

To keep it interpretable, the surface distance is converted into an EQUIVALENT
ANGLE: for each object, rotate its own cloud by known angles and record the
resulting surface distance, then invert that calibration. The result reads in
degrees and is directly comparable to the geodesic number.

THE CONTROL THIS NEEDS
Surface distance saturates, so the equivalent angle reads BELOW the geodesic even
for a perfectly asymmetric object -- validation measured a real 90 deg rotation of
an asymmetric shape as 75.7 deg. Comparing equivalent against geodesic directly
would therefore show "inflation" whether or not any symmetry exists.

So each episode gets a MATCHED RANDOM CONTROL: rotate the object by a random axis
at exactly the geodesic angle the model actually erred by, and measure ITS
equivalent angle. That is what a generic error of the same size looks like through
this lens. Same structure as E15's jitter null.

READING IT
  model equivalent ~ matched random control -> the model's errors are generic
      rotations. No aliasing, the metric is honest, and the diagnosis stands
      against a serious alternative.
  model equivalent MUCH BELOW the control  -> the model's errors land
      preferentially on poses that leave the shape unchanged, i.e. symmetry
      copies. Every rotation number here is then inflated and a surface-based
      loss is the next thing to build.

Ground truth plus one checkpoint. Sealed test is never touched.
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
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device

DEG = 180.0 / torch.pi
# Angles used to calibrate surface distance against rotation angle, per object.
CALIBRATION = (5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0)
MAX_POINTS = 400


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (c * np.eye(3) + s * cross + (1 - c) * np.outer(axis, axis)).T


def surface_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric mean Chamfer distance between two point sets."""
    gap = np.linalg.norm(a[:, None] - b[None], axis=-1)
    return 0.5 * (float(gap.min(1).mean()) + float(gap.min(0).mean()))


def calibrate(shape: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Surface distance as a function of rotation angle, for this object.

    Averaged over several random axes, since a symmetric object's response is
    axis dependent and we want the typical relationship.
    """
    rng = np.random.default_rng(seed)
    angles, distances = [], []
    for angle in CALIBRATION:
        values = []
        for _ in range(3):
            axis = rng.normal(size=3)
            rotated = shape @ axis_angle(axis, math.radians(angle))
            values.append(surface_distance(shape, rotated))
        angles.append(angle)
        distances.append(float(np.mean(values)))
    return np.array(angles), np.array(distances)


def equivalent_angle(distance: float, angles: np.ndarray,
                     curve: np.ndarray) -> float:
    """Invert the calibration: what rotation would produce this distance?

    The curve is monotone for an asymmetric object and saturates for a symmetric
    one, so it is made monotone by running maximum before inverting.
    """
    monotone = np.maximum.accumulate(curve)
    if distance <= monotone[0]:
        return float(angles[0] * distance / max(monotone[0], 1e-12))
    if distance >= monotone[-1]:
        return float(angles[-1])
    return float(np.interp(distance, monotone, angles))


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=208)
    parser.add_argument("--rest-window", type=int, default=10,
                        help="final frames, where symmetry aliasing should bite")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    heads = int(state.get("heads", 1))
    seed_all(args.seed)
    model = build(config, device, heads, config.model.blocks, "kabsch")
    model.load_state_dict(state["model"], strict=True)
    model.gradient_checkpointing = False
    model.eval()
    print(f"  K={heads} checkpoint, step {state.get('step')}", flush=True)

    pool = dataset(args.dataset, manifest, "validation", families=("rigid",),
                   seed=args.seed)
    rows = []
    with torch.no_grad():
        for index in range(min(args.episodes, len(pool))):
            batch = to_device(pool[index], device)
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            valid = targets.valid_rotation & batch["target_mask"].any(2)
            if not bool(valid.any()):
                continue
            shape, _, radius = centered_reference(batch["x1"], batch["input_mask"])
            cloud = shape[0][batch["input_mask"][0]].cpu().numpy()
            if len(cloud) > MAX_POINTS:
                pick = np.linspace(0, len(cloud) - 1, MAX_POINTS).astype(int)
                cloud = cloud[pick]
            scale = float(radius[0])
            angles, curve = calibrate(cloud / scale, args.seed)

            frames = output.rotation.shape[1]
            window = range(max(frames - args.rest_window, 0), frames)
            unit = cloud / scale
            rng = np.random.default_rng(args.seed + index)
            geodesic, equivalent, control = [], [], []
            for frame in window:
                if not bool(valid[0, frame]):
                    continue
                predicted = unit @ output.rotation[0, frame].cpu().numpy()
                truth = unit @ targets.rotation[0, frame].cpu().numpy()
                angle = float(
                    rotation_geodesic(output.rotation[0, frame],
                                      targets.rotation[0, frame]) * DEG
                )
                geodesic.append(angle)
                equivalent.append(
                    equivalent_angle(surface_distance(predicted, truth),
                                     angles, curve)
                )
                # Matched control: a generic rotation of the SAME magnitude.
                matched = []
                for _ in range(2):
                    axis = rng.normal(size=3)
                    nudged = truth @ axis_angle(axis, math.radians(angle))
                    matched.append(
                        equivalent_angle(surface_distance(nudged, truth),
                                         angles, curve)
                    )
                control.append(float(np.mean(matched)))
            if not geodesic:
                continue
            rows.append({
                "uid": pool.rows[index]["uid"],
                "geodesic": float(np.mean(geodesic)),
                "equivalent": float(np.mean(equivalent)),
                "control": float(np.mean(control)),
                "saturation": float(curve[-1]),
                "calibration_at_90": float(curve[CALIBRATION.index(90.0)]),
            })
            if len(rows) % 32 == 0:
                print(f"    scored {len(rows)}", flush=True)

    geodesic = np.array([r["geodesic"] for r in rows])
    equivalent = np.array([r["equivalent"] for r in rows])
    control = np.array([r["control"] for r in rows])
    # The quantity of interest: how far BELOW a generic rotation of the same
    # magnitude the model's error reads. Positive means aliasing.
    gap = control - equivalent
    # An object whose surface distance saturates well below its 90 deg value has
    # little rotational structure -- a proxy for "symmetric or nearly so".
    ratio = np.array([r["calibration_at_90"] / max(r["saturation"], 1e-9)
                      for r in rows])

    print(f"\n  {len(rows)} validation episodes, resting window\n")
    print(f"  {'rotation geodesic (reported)':<38} {geodesic.mean():>7.2f}°")
    print(f"  {'surface-equivalent, model error':<38} {equivalent.mean():>7.2f}°")
    print(f"  {'surface-equivalent, matched random':<38} {control.mean():>7.2f}°")
    print(f"  {'aliasing (control - model)':<38} {gap.mean():>+7.2f}°")
    print(f"\n  episodes where the model reads below the matched control by:")
    for threshold in (5, 10, 20, 40):
        print(f"    > {threshold:>3}°  {100*(gap > threshold).mean():>5.1f}%")
    print(f"\n  most rotation-insensitive third of objects "
          f"(surface distance saturates early):")
    order = np.argsort(ratio)[::-1][: max(len(rows) // 3, 1)]
    print(f"    geodesic {geodesic[order].mean():.2f}°   "
          f"equivalent {equivalent[order].mean():.2f}°   "
          f"inflation {gap[order].mean():+.2f}°")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e23_shape_error",
        "episodes": len(rows),
        "geodesic_mean": float(geodesic.mean()),
        "equivalent_mean": float(equivalent.mean()),
        "matched_control_mean": float(control.mean()),
        "aliasing_mean": float(gap.mean()),
        "fraction_over_10": float((gap > 10).mean()),
        "fraction_over_20": float((gap > 20).mean()),
        "rows": rows,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    if gap.mean() > 5.0:
        print(f"    ALIASING IS REAL: {gap.mean():.1f}° below a matched random error.")
        print("    The model's mistakes land preferentially on poses that leave the")
        print("    shape unchanged, so the reported rotation error overstates what")
        print("    is physically wrong. Every rotation number here is inflated and a")
        print("    surface-based loss is the next thing to build.")
    elif gap.mean() > 2.0:
        print(f"    SMALL BUT REAL ({gap.mean():.1f}° below the matched control).")
        print("    Worth reporting a surface-aware metric alongside the geodesic;")
        print("    does not overturn the diagnosis.")
    else:
        print(f"    NOT A FACTOR ({gap.mean():+.1f}° against the matched control).")
        print("    The model's errors are indistinguishable from generic rotations of")
        print("    the same size, so they are genuine pose errors rather than")
        print("    symmetry copies. The diagnosis is confirmed against a serious")
        print("    alternative explanation.")


if __name__ == "__main__":
    main()
