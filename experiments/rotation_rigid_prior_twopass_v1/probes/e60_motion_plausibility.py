"""E60: does the MOTION look real? The metric this project never had.

Every number in this project scores a POSE -- geodesic error to the truth, resting
tilt, stability margin. Nothing scores whether the movement looks physical. That is
the gap the stable-face readout fell into: it injects 83 deg of rotation where the
true trajectory holds about 20, visible as a pause, a 15.9 deg/frame lurch, then a
dead freeze, and no aggregate number flagged it until someone rendered the video.

So this measures four things, each as a COMPARISON against ground truth on the same
rollout rather than against an absolute threshold. Comparative by design: a settling
rigid body's plausible ranges depend on its size, its material and how hard it was
hit, and GT is the only reference that carries all of that.

  1. ROTATION STEP     per-frame rotation increment, from Kabsch between
                       consecutive frames, compared to GT's step AT THE SAME TIME.
                       The time-localisation is essential and a first version of
                       this probe got it wrong: GT's own per-frame step reaches
                       4-17 deg at the bounces, so a global-maximum comparison
                       cannot see a large step injected LATE, where the real
                       motion has already gone quiet. That is exactly the
                       stable-face artefact -- 15.9 deg/frame at frames 43-47
                       against GT's 0.5-1.1 there.
  2. TRANSLATION STEP  per-frame centre-of-mass displacement, over the radius.
  3. PENETRATION       deepest excursion below the boundary, over the radius. GT
                       is ~0 by construction, so any excess is the model's.
  4. REST BEHAVIOUR    motion after the rollout's own rest onset. Two-sided, and
                       that matters: too much means it never settles, too LITTLE
                       means it was frozen to a constant pose, which is equally
                       unphysical and is exactly what the readout does (0.00
                       against GT's 0.1-0.6 deg/frame).

FLAGS, so a regression is visible without reading five columns. Each fires on a
ratio to the same rollout's ground truth:

  spike        some frame's step > 3x GT's step in a window around that frame,
               AND above GT's own 95th percentile for the rollout, so a genuine
               bounce matched by a genuine bounce does not fire
  drift        mean rotation step > 3x GT's mean
  penetration  depth exceeds GT's by more than 2% of the radius
  frozen       post-rest motion < 0.3x GT's
  restless     post-rest motion > 3x GT's

ACCEPTANCE TEST (`--acceptance`), and it is SYNTHETIC for a reason. The stable-face
readout's rollouts were never exported -- both directories named `stable_face_*`
record their pipeline as "non-penetration + seated descent + noise-kick", which is
the seated-descent pipeline, not the readout. So instead of testing on data that does
not exist, the test INJECTS the artefact: take a real ground-truth trajectory, apply
83 deg of rotation over 5 frames before its rest onset, then hold one constant pose
to the end. That is the readout's construction, with its magnitude taken from section
9.3. The metric must flag it, and must NOT flag the untouched ground truth.

Testing the detector on a controlled instance of the exact defect is stronger than
testing it on one real example anyway: the magnitude is known, so the test also
measures sensitivity rather than just firing or not.

Reads exported point trajectories (`baseline.npz` / `best.npz` /
`ground_truth.npz`), so it needs no model and no training, and it works on any
rollout the export pipeline has written.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

DEG = 180.0 / math.pi


def kabsch_rotation(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """Rotation taking centred `source` onto centred `destination`, row-vector
    convention to match this codebase (see e58's sign note)."""
    covariance = source.T @ destination
    u, _, vh = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(u @ vh))
    correction = np.diag([1.0, 1.0, float(sign)])
    return u @ correction @ vh


def rotation_angle(matrix: np.ndarray) -> float:
    trace = float(np.trace(matrix))
    return float(np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))))


def per_frame(positions: np.ndarray, active: np.ndarray):
    """Per-frame rotation increment (degrees) and COM displacement, frame to frame."""
    frames = positions.shape[0]
    rotation_steps, translation_steps = [], []
    for t in range(frames - 1):
        mask = active[t] & active[t + 1]
        if int(mask.sum()) < 4:
            continue
        a, b = positions[t][mask], positions[t + 1][mask]
        centre_a, centre_b = a.mean(0), b.mean(0)
        rotation_steps.append(
            rotation_angle(kabsch_rotation(a - centre_a, b - centre_b)))
        translation_steps.append(float(np.linalg.norm(centre_b - centre_a)))
    return np.array(rotation_steps), np.array(translation_steps)


def rest_onset(rotation_steps: np.ndarray, threshold: float) -> int:
    """First frame from which every later step stays under `threshold`.

    Scanned backwards so rest is absorbing by construction -- a late re-bounce
    cannot be swallowed by an earlier quiet stretch. Same shape as e37's scan.
    """
    onset = len(rotation_steps)
    for t in range(len(rotation_steps) - 1, -1, -1):
        if rotation_steps[t] > threshold:
            break
        onset = t
    return onset


def penetration(positions: np.ndarray, active: np.ndarray,
                floor_z: float) -> float:
    """Deepest excursion below the boundary, in world units (0 if never below)."""
    worst = 0.0
    for t in range(positions.shape[0]):
        mask = active[t]
        if not mask.any():
            continue
        lowest = float(positions[t][mask][:, 2].min())
        worst = min(worst, lowest - floor_z)
    return -worst


def radius_of(positions: np.ndarray, active: np.ndarray) -> float:
    mask = active[0]
    cloud = positions[0][mask]
    return float(np.linalg.norm(cloud - cloud.mean(0), axis=-1).max())


def describe(positions: np.ndarray, active: np.ndarray, floor_z: float,
             rest_threshold: float, truth_steps: np.ndarray | None = None):
    rotation_steps, translation_steps = per_frame(positions, active)
    if not len(rotation_steps):
        return None
    spike_ratio, spike_frame = ((0.0, -1) if truth_steps is None
                                else local_spike(rotation_steps, truth_steps))
    radius = max(radius_of(positions, active), 1e-9)
    onset = rest_onset(rotation_steps, rest_threshold)
    after = rotation_steps[onset:]
    return {
        "frames": int(positions.shape[0]),
        "rotation_mean": float(rotation_steps.mean()),
        "rotation_max": float(rotation_steps.max()),
        "rotation_p99": float(np.percentile(rotation_steps, 99)),
        "translation_mean": float(translation_steps.mean() / radius),
        "translation_max": float(translation_steps.max() / radius),
        "penetration_over_radius": float(penetration(positions, active, floor_z)
                                         / radius),
        "rest_onset": int(onset),
        "post_rest_rotation_mean": float(after.mean()) if len(after) else 0.0,
        "post_rest_frames": int(len(after)),
        "total_rotation": float(rotation_steps.sum()),
        "spike_ratio": spike_ratio, "spike_frame": spike_frame,
        "steps": rotation_steps,
    }


def local_spike(candidate_steps: np.ndarray, truth_steps: np.ndarray,
                window: int = 1):
    """Worst (step / local GT step) ratio, and where it happens.

    Localised because the artefact is a large rotation at a time the real motion
    is quiet, not a large rotation anywhere. The reference is the MAX GT step in a
    narrow window, which is conservative -- it makes the ratio smaller and the
    flag harder to fire.

    The window is +-1 frame and was tuned once, for a reason worth recording:
    at +-4 the detector missed 42% of injected artefacts, because a real bounce
    four frames away was large enough to excuse a 16 deg/frame spike at a quiet
    frame. One frame of slop absorbs timing misalignment between a prediction and
    the truth without reaching the nearest bounce. Note the construction also
    guarantees ground truth can never flag itself: the window includes the frame
    itself, so its own ratio is at most 1.
    """
    length = min(len(candidate_steps), len(truth_steps))
    if length == 0:
        return 0.0, -1
    threshold = float(np.percentile(truth_steps[:length], 95))
    worst, index = 0.0, -1
    for t in range(length):
        low, high = max(0, t - window), min(length, t + window + 1)
        local = float(truth_steps[low:high].max())
        step = float(candidate_steps[t])
        if step <= threshold:          # not large by this rollout's own standard
            continue
        ratio = step / max(local, 1e-6)
        if ratio > worst:
            worst, index = ratio, t
    return worst, index


def flags(candidate: dict, truth: dict) -> dict:
    """Each flag is a ratio against the SAME rollout's ground truth."""
    def ratio(key, floor=1e-6):
        return candidate[key] / max(truth[key], floor)
    post = ratio("post_rest_rotation_mean")
    spike_ratio = candidate["spike_ratio"]
    return {
        "spike": bool(spike_ratio > 3.0),
        "drift": bool(ratio("rotation_mean") > 3.0),
        "penetration": bool(candidate["penetration_over_radius"]
                            - truth["penetration_over_radius"] > 0.02),
        "frozen": bool(post < 0.3),
        "restless": bool(post > 3.0),
        "_spike_ratio": round(spike_ratio, 2),
        "_spike_frame": candidate["spike_frame"],
        "_post_rest_ratio": round(post, 2),
    }


def inject_artefact(positions: np.ndarray, active: np.ndarray,
                    truth_steps: np.ndarray, rest_threshold: float,
                    total_degrees: float = 83.0, ramp: int = 5):
    """Reproduce the stable-face readout's construction on a real trajectory.

    `total_degrees` over `ramp` frames just before rest onset, then one constant
    pose held to the end. 83 deg over 5 frames is section 9.3's measurement, and
    the point of using it is that the detector is then tested against a known
    magnitude rather than an anecdote.
    """
    onset = rest_onset(truth_steps, rest_threshold)
    start = max(onset - ramp, 1)
    output = positions.copy()
    axis = np.array([0.3, 0.5, 0.81])
    axis = axis / np.linalg.norm(axis)
    skew = np.array([[0.0, -axis[2], axis[1]],
                     [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])

    def rotation(degrees):
        angle = math.radians(degrees)
        return (np.eye(3) + math.sin(angle) * skew
                + (1 - math.cos(angle)) * (skew @ skew))

    for index, frame in enumerate(range(start, min(onset, positions.shape[0]))):
        fraction = (index + 1) / ramp
        matrix = rotation(total_degrees * fraction)
        centre = positions[frame][active[frame]].mean(0)
        output[frame] = (positions[frame] - centre) @ matrix + centre
    held = min(onset, positions.shape[0]) - 1
    if held >= 0:
        for frame in range(held + 1, positions.shape[0]):
            output[frame] = output[held]          # frozen: one pose to the end
            active[frame] = active[held]
    return output, active


def load(path: Path):
    data = np.load(path)
    return data["point_positions"][0], data["point_active"][0].astype(bool)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exports", default="exports/stable_face_v1",
                        help="directory of <uid>/<rollout>/{baseline,best,"
                             "ground_truth}.npz")
    parser.add_argument("--rest-threshold", type=float, default=1.0,
                        help="degrees/frame below which a rollout counts as resting")
    parser.add_argument("--acceptance", action="store_true",
                        help="assert the known stable-face artefact is detected")
    parser.add_argument("--out", default="runs/plan_v3/e60_motion_plausibility.json")
    args = parser.parse_args()

    root = Path(args.exports)
    rollouts = sorted(p.parent for p in root.glob("*/*/ground_truth.npz"))
    print(f"  {len(rollouts)} rollouts under {root}\n")
    if not rollouts:
        raise SystemExit("no exported rollouts found")

    records = []
    for folder in rollouts:
        floor_z = 0.0
        metadata = folder / "metadata.json"
        if metadata.exists():
            floor_z = float(json.loads(metadata.read_text())
                            .get("boundary_conditions", {}).get("floor_z_m", 0.0))
        truth_positions, truth_active = load(folder / "ground_truth.npz")
        truth = describe(truth_positions, truth_active, floor_z,
                         args.rest_threshold)
        if truth is None:
            continue
        reference = truth["steps"]
        entry = {"rollout": f"{folder.parent.name[:8]}/{folder.name}",
                 "ground_truth": truth, "arms": {}}
        for name in ("baseline", "best"):
            path = folder / f"{name}.npz"
            if not path.exists():
                continue
            described = describe(*load(path), floor_z, args.rest_threshold,
                                 reference)
            if described is None:
                continue
            entry["arms"][name] = {**described, "flags": flags(described, truth)}
        if args.acceptance:
            injected = describe(*inject_artefact(truth_positions, truth_active,
                                                 reference, args.rest_threshold),
                                floor_z, args.rest_threshold, reference)
            if injected is not None:
                entry["arms"]["injected"] = {
                    **injected, "flags": flags(injected, truth)}
            control = describe(truth_positions, truth_active, floor_z,
                               args.rest_threshold, reference)
            entry["arms"]["gt-as-control"] = {
                **control, "flags": flags(control, truth)}
        records.append(entry)

    print(f"  ROTATION PER FRAME, degrees · and the flags each arm raises\n")
    print(f"  {'rollout':<22}{'arm':<10}{'mean':>7}{'max':>8}{'post-rest':>11}"
          f"{'total':>8}   flags")
    for record in records:
        truth = record["ground_truth"]
        print(f"  {record['rollout']:<22}{'GT':<10}{truth['rotation_mean']:7.2f}"
              f"{truth['rotation_max']:8.2f}{truth['post_rest_rotation_mean']:11.2f}"
              f"{truth['total_rotation']:8.1f}")
        for name, arm in record["arms"].items():
            fired = [k for k, v in arm["flags"].items()
                     if v is True and not k.startswith("_")]
            print(f"  {'':<22}{name:<10}{arm['rotation_mean']:7.2f}"
                  f"{arm['rotation_max']:8.2f}{arm['post_rest_rotation_mean']:11.2f}"
                  f"{arm['total_rotation']:8.1f}   "
                  f"{', '.join(fired) if fired else '-'}")

    summary = {}
    for name in ("baseline", "best", "injected", "gt-as-control"):
        present = [r["arms"][name] for r in records if name in r["arms"]]
        if not present:
            continue
        summary[name] = {
            "rollouts": len(present),
            "rotation_max_mean": float(np.mean([a["rotation_max"] for a in present])),
            "flag_rates": {
                key: float(np.mean([a["flags"][key] for a in present]))
                for key in ("spike", "drift", "penetration", "frozen", "restless")
            },
        }
    for record in records:                       # numpy arrays are not JSON
        record["ground_truth"].pop("steps", None)
        for arm in record["arms"].values():
            arm.pop("steps", None)

    print(f"\n  FLAG RATES across {len(records)} rollouts")
    print(f"  {'arm':<10}{'max step':>10}{'spike':>8}{'drift':>8}{'penetr':>8}"
          f"{'frozen':>8}{'restless':>10}")
    for name, row in summary.items():
        rates = row["flag_rates"]
        print(f"  {name:<10}{row['rotation_max_mean']:10.2f}"
              f"{rates['spike']:8.0%}{rates['drift']:8.0%}{rates['penetration']:8.0%}"
              f"{rates['frozen']:8.0%}{rates['restless']:10.0%}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"rest_threshold": args.rest_threshold, "summary": summary,
         "rollouts": records}, indent=2))
    print(f"\n  wrote {args.out}")

    if args.acceptance:
        injected = summary.get("injected", {}).get("flag_rates", {})
        control = summary.get("gt-as-control", {}).get("flag_rates", {})
        print(f"\n  ACCEPTANCE TEST — inject 83 deg over 5 frames, then freeze")
        checks = [
            ("the injected artefact raises `spike`", injected.get("spike", 0) > 0.8),
            ("the injected artefact raises `frozen`", injected.get("frozen", 0) > 0.8),
            ("untouched ground truth raises NO spike",
             control.get("spike", 1) < 0.01),
            ("untouched ground truth raises NO freeze",
             control.get("frozen", 1) < 0.01),
        ]
        for label, ok in checks:
            print(f"    [{'PASS' if ok else 'FAIL'}] {label}")
        if all(ok for _, ok in checks):
            print(f"\n  PASS — the metric detects an injected 83 deg/5-frame "
                  f"correction and the\n  freeze that follows it, and stays silent "
                  f"on real trajectories.")
        else:
            raise SystemExit(
                "\n  FAIL — this metric does not catch the artefact it was built "
                "for.\n  Do not use it to judge anything until it does.")


if __name__ == "__main__":
    main()
