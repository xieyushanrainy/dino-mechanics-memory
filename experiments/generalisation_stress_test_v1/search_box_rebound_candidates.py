#!/usr/bin/env python3
"""Search held-out rigid box rollouts for a clear inward-wall rebound example.

The script is inference-only.  It preserves the primary boundary-intervention
cohort and writes a separate candidate-search record under
``runs/evaluation_generalisation_stress_test_v1``.  Each candidate compares the
unchanged box with the relevant wall moved inward by 0.50 object radii.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

import common
import run_test_boundary_intervention as boundary


EXPERIMENT = "boundary_rebound_candidate_search_v1"
CONTACT_GAP_FRACTION = boundary.CONTACT_GAP_FRACTION


def rigid_test_rollouts() -> list[tuple[str, int]]:
    """Return a deterministic shuffle of retained box rollouts for test UIDs."""
    candidates = []
    for row in common.load_raw_manifest()["splits"]["test"]:
        if row["cohort"] == "soft_inclusive":
            continue
        for rollout in row.get("environments", {}).get("box", {}).get("retained_rollouts", []):
            candidates.append((row["uid"], int(rollout)))
    random.Random(common.SELECTION_SEED).shuffle(candidates)
    return candidates


def normal_motion(points: np.ndarray, point: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """COM displacement along a boundary's inward normal, in metres/frame."""
    com = points.mean(axis=1)
    normal_position = (com - point[None]) @ normal
    return np.diff(normal_position)


def evaluate_case(harness, uid: str, rollout: int, output_dir: Path) -> dict | None:
    batch = harness.batch(uid, rollout, "box")
    ground_truth = boundary.original_ground_truth_contact(batch, uid, "box")
    if ground_truth is None:
        return None
    plane = ground_truth["relevant_plane"]
    radius = float(ground_truth["radius"])
    if not boundary.intervention_set_is_admissible(batch, uid, "box", plane, radius):
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    original_prediction = common.predict_rich(harness, batch)
    original = boundary.run_condition(
        harness, batch, uid, "box", "rigid", rollout, "original", plane, 0.0,
        original_prediction, output_dir,
    )
    inward_name = f"relevant_wall_{plane}_inward_0.50r"
    inward = boundary.run_condition(
        harness, batch, uid, "box", "rigid", rollout, inward_name, plane,
        0.50 * radius, original_prediction, output_dir,
    )
    if inward["status"] != "success":
        return None

    first_contact = int(inward["predicted_first_contact_frame"])
    if first_contact < 0:
        return None

    moved_point, normal = boundary._plane_point_normal_numpy(uid, "box", plane)
    moved_point = moved_point + 0.50 * radius * normal
    original_points = np.load(output_dir / "original" / "predicted_trajectory.npz")["point_positions"][0]
    inward_points = np.load(output_dir / inward_name / "predicted_trajectory.npz")["point_positions"][0]
    active = np.load(output_dir / inward_name / "predicted_trajectory.npz")["active_point_mask"]
    inward_clearance = boundary.min_signed_distance_series(
        inward_points, active, moved_point, normal
    ) / radius
    separation_after = np.flatnonzero(
        inward_clearance[first_contact + 1:] > CONTACT_GAP_FRACTION
    )
    first_separation = (
        int(first_contact + 1 + separation_after[0]) if len(separation_after) else -1
    )
    horizon_end = first_separation if first_separation >= 0 else min(60, first_contact + 12)
    original_steps = normal_motion(original_points, moved_point, normal)
    inward_steps = normal_motion(inward_points, moved_point, normal)
    original_reverses = bool((original_steps[first_contact:horizon_end] > 1e-6).any())
    inward_reverses = bool((inward_steps[first_contact:horizon_end] > 1e-6).any())
    return {
        "uid": uid,
        "rollout": rollout,
        "plane": plane,
        "radius": radius,
        "ground_truth_first_contact_frame": ground_truth["ground_truth_first_contact_frame"],
        "original_first_contact_frame": int(original["predicted_first_contact_frame"]),
        "inward_first_contact_frame": first_contact,
        "first_separation_frame": first_separation,
        "maximum_separation_radius": float(inward_clearance[first_contact:].max()),
        "original_reverses_before_separation": original_reverses,
        "inward_reverses_before_separation": inward_reverses,
        "clear_rebound_candidate": bool(
            int(original["predicted_first_contact_frame"]) < 0
            and first_separation >= 0
            and not original_reverses
            and inward_reverses
        ),
        "output_dir": str(output_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--max-cases", type=int, default=24)
    args = parser.parse_args()

    harness = common.Harness.load(device=args.device)
    root = common.OUTPUT_ROOT / EXPERIMENT
    results = []
    for index, (uid, rollout) in enumerate(rigid_test_rollouts()[:args.max_cases], 1):
        output_dir = root / "rigid" / uid / "box" / f"rollout_{rollout:02d}"
        print(f"[{index}/{args.max_cases}] {uid} rollout {rollout}", flush=True)
        try:
            record = evaluate_case(harness, uid, rollout, output_dir)
        except Exception as error:  # preserve the result of the remaining search cases
            record = {"uid": uid, "rollout": rollout, "status": "failed", "error": repr(error)}
        if record is not None:
            results.append(record)
            common.atomic_write_json(root / "candidate_results.json", {"records": results})

    valid = [record for record in results if record.get("clear_rebound_candidate")]
    valid.sort(key=lambda record: (
        record["first_separation_frame"] - record["inward_first_contact_frame"],
        -record["maximum_separation_radius"],
    ))
    summary = {"records": results, "clear_rebound_candidates": valid}
    common.atomic_write_json(root / "candidate_results.json", summary)
    print(json.dumps({"evaluated": len(results), "clear_candidates": valid[:5]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
