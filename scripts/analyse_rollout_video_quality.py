#!/usr/bin/env python3
"""Classify rendered rollouts against long-horizon and resting-pose benchmarks.

Every rollout directory that holds ``predicted_trajectory.npz`` is compared with
the frozen solver trajectory for the same UID, environment and rollout.  Two
benchmarks are reported, both scale-free in the object radius so soft and rigid
cohorts stay comparable:

``horizon_drift``
    The mean predicted point error over the final ``--horizon-fraction`` of the
    trajectory.  The tag marks the worst rollouts, either by a global quantile
    over everything analysed or by an explicit normalized threshold.

``unreasonable_resting_pose``
    The object has come to rest, touches the floor and nothing else, and its
    floor contact patch is tiny next to its own footprint.  The same measurement
    runs on the solver trajectory so a physically thin resting pose that the
    data itself contains is not charged to the model.  The default contact-area
    threshold is calibrated against the solver: on the frozen validation and
    test renders, only about five percent of settled solver poses rest on less
    than a tenth of their own footprint.

This script only reads run outputs and the frozen dataset.  It renders nothing
and writes one metadata file.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import canonical_targets
from dino_mechanics_memory.losses import (
    causal_com_floor_multibounce_envelope,
    multi_bounce_envelope_phase_clock,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO_ROOT = ROOT / "video/material_routed_directional_mvp_v4_multibounce_projected"
DEFAULT_MANIFEST = ROOT / "data/manifests/rigid_multiboundary_v2.json"
VIDEO_ROLES = {
    "predicted_points": "rollout_00_overlay.mp4",
    "predicted_mesh": "rollout_00_mesh.mp4",
    "ground_truth_points": "ground_truth/rollout_00_overlay.mp4",
    "ground_truth_mesh": "ground_truth/rollout_00_mesh.mp4",
    "first_frame": "frames/frame_00.png",
    "first_frame_force": "frames/frame_00_force.png",
}


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    value.add_argument("--dataset", type=Path, default=ROOT / "new_datasets")
    value.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    value.add_argument("--output", type=Path, help="Defaults to <video-root>/rollout_quality_metadata.json")
    value.add_argument(
        "--horizon-fraction", type=float, default=0.10,
        help="Trailing fraction of frames scored as the long horizon",
    )
    value.add_argument(
        "--horizon-drift-quantile", type=float, default=0.90,
        help="Tag rollouts at or above this quantile of the long-horizon error",
    )
    value.add_argument(
        "--horizon-drift-threshold", type=float,
        help="Absolute normalized long-horizon error to tag instead of the quantile",
    )
    value.add_argument(
        "--contact-fraction", type=float, default=0.05,
        help="Boundary band counted as contact, as a fraction of the object radius",
    )
    value.add_argument(
        "--rest-speed-fraction", type=float, default=0.01,
        help="Settled per-frame speed ceiling over the horizon, in object radii",
    )
    value.add_argument(
        "--contact-area-ratio", type=float, default=0.10,
        help="Floor contact area below this fraction of the footprint is unreasonable",
    )
    value.add_argument(
        "--calibrate-contact-quantile", type=float,
        help="Replace --contact-area-ratio with this quantile of the settled solver poses",
    )
    value.add_argument(
        "--skip-reconstruction", action="store_true",
        help="Omit the RMSE and canonical deformation block, which needs torch",
    )
    value.add_argument("--indent", type=int, default=2)
    return value


def require_file(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def manifest_rows(manifest: dict) -> dict[str, dict]:
    return {
        (split, row["uid"]): row
        for split, rows in manifest["splits"].items()
        for row in rows
    }


def convex_hull_area(points: np.ndarray) -> tuple[float, float]:
    """Return the planar convex-hull area and diameter of 2-D ``points``."""
    if len(points) < 3:
        if len(points) < 2:
            return 0.0, 0.0
        return 0.0, float(np.linalg.norm(points[1] - points[0]))
    order = np.lexsort((points[:, 1], points[:, 0]))
    ordered = points[order]
    unique = ordered[np.insert(np.any(np.diff(ordered, axis=0) != 0, axis=1), 0, True)]
    if len(unique) < 3:
        spread = unique.max(0) - unique.min(0)
        return 0.0, float(np.hypot(*spread))

    def half(sequence: np.ndarray) -> list[np.ndarray]:
        chain: list[np.ndarray] = []
        for point in sequence:
            while len(chain) >= 2:
                first, second = chain[-1] - chain[-2], point - chain[-2]
                if first[0] * second[1] - first[1] * second[0] > 0:
                    break
                chain.pop()
            chain.append(point)
        return chain

    hull = np.asarray(half(unique)[:-1] + half(unique[::-1])[:-1], dtype=np.float64)
    if len(hull) < 3:
        spread = unique.max(0) - unique.min(0)
        return 0.0, float(np.hypot(*spread))
    shifted = np.roll(hull, -1, axis=0)
    area = 0.5 * abs(float(np.sum(hull[:, 0] * shifted[:, 1] - shifted[:, 0] * hull[:, 1])))
    diameter = float(np.max(np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=-1)))
    return area, diameter


def resting_report(
    positions: np.ndarray, active: np.ndarray, radius: float,
    planes: list[dict], horizon: int, args: argparse.Namespace,
) -> dict:
    """Measure how the final frame rests against the environment boundaries.

    ``qualifies`` says the pose is eligible for the resting benchmark at all:
    the object has stopped moving over the horizon, it is down on the floor, and
    no other collider is in contact.  Whether the pose is unreasonable then
    depends only on how small its contact patch is.
    """
    final = positions[-1][active]
    steps = np.linalg.norm(np.diff(positions[-horizon - 1:], axis=0), axis=-1)[:, active]
    step = float(steps.mean())
    contact_band = args.contact_fraction * radius
    floor_distance = None
    wall_contacts = 0
    minimum_distance = float("inf")
    for plane in planes:
        point = np.asarray(plane["point"], dtype=np.float64)
        normal = np.asarray(plane["normal"], dtype=np.float64)
        # Written as a masked product rather than a matmul: the macOS Accelerate
        # BLAS backend raises spurious floating-point warnings for this shape.
        distance = ((final - point) * normal).sum(-1)
        minimum_distance = min(minimum_distance, float(distance.min()))
        if plane["name"] == "floor":
            floor_distance = distance
        elif int(np.count_nonzero(distance <= contact_band)):
            wall_contacts += 1
    if floor_distance is None:
        raise ValueError("environment does not declare a floor plane")
    touching = floor_distance <= contact_band
    contact_area, contact_diameter = convex_hull_area(final[touching][:, :2])
    footprint_area, footprint_diameter = convex_hull_area(final[:, :2])
    settled = step <= args.rest_speed_fraction * radius
    on_floor = float(floor_distance.min()) <= contact_band
    return {
        "settled": settled,
        "on_floor": on_floor,
        "qualifies": bool(settled and on_floor and wall_contacts == 0),
        "horizon_step_normalised": step / radius,
        "floor_clearance_normalised": float(floor_distance.min()) / radius,
        "floor_contact_points": int(np.count_nonzero(touching)),
        "wall_contact_planes": wall_contacts,
        "contact_area_m2": contact_area,
        "footprint_area_m2": footprint_area,
        "contact_area_ratio": contact_area / footprint_area if footprint_area > 0 else 0.0,
        "contact_diameter_normalised": contact_diameter / (2.0 * radius),
        "footprint_diameter_normalised": footprint_diameter / (2.0 * radius),
        "minimum_signed_distance_normalised": minimum_distance / radius,
    }


def analyse(
    predicted: np.ndarray, truth: np.ndarray, active: np.ndarray,
    planes: list[dict], args: argparse.Namespace,
) -> dict:
    # The reference frame is x1, matching the radius gauge the model trains on.
    centre = truth[1][active].mean(0)
    radius = float(np.linalg.norm(truth[1][active] - centre, axis=-1).max())
    radius = max(radius, 1e-6)
    frames = len(truth)
    horizon = max(int(round(args.horizon_fraction * frames)), 1)
    error = np.linalg.norm(predicted - truth, axis=-1)[:, active].mean(1) / radius
    # Frames 0 and 1 are the observed inputs and are identical by construction.
    future = error[2:]
    early = float(future[:horizon].mean())
    long_horizon = float(error[-horizon:].mean())
    return {
        "frames": frames,
        "horizon_frames": horizon,
        "object_radius_m": radius,
        "active_points": int(np.count_nonzero(active)),
        "observed_frame_error_normalised": float(error[:2].max()),
        "mean_error_normalised": float(future.mean()),
        "early_error_normalised": early,
        "long_horizon_error_normalised": long_horizon,
        "drift_growth": long_horizon / early if early > 0 else float("inf"),
        "final_frame_error_normalised": float(error[-1]),
        "prediction_rest": resting_report(predicted, active, radius, planes, horizon, args),
        "ground_truth_rest": resting_report(truth, active, radius, planes, horizon, args),
    }


def record_key(record: dict) -> str:
    return "{split}/{family}/{uid}/{boundary}/{rollout}".format(**record)


def carry_annotations(output: Path, records: list[dict]) -> int:
    """Re-attach manual verdicts written by the review site.

    The analysis owns everything it computes and rewrites this file wholesale,
    so hand annotations would be lost on every re-run unless they are read back
    out of the previous file first.
    """
    if not output.is_file():
        return 0
    try:
        previous = json.loads(output.read_text())
    except (OSError, json.JSONDecodeError):
        return 0
    existing = {
        record_key(record): record["annotation"]
        for record in previous.get("records", [])
        if record.get("annotation")
    }
    carried = 0
    for record in records:
        annotation = existing.get(record_key(record))
        if annotation is not None:
            record["annotation"] = annotation
            carried += 1
    return carried


def annotation_summary(records: list[dict]) -> dict:
    annotated = [record for record in records if record.get("annotation")]
    return {
        "annotated": len(annotated),
        "success": sum(item["annotation"].get("verdict") == "success" for item in annotated),
        "fail": sum(item["annotation"].get("verdict") == "fail" for item in annotated),
        "reason_counts": dict(Counter(
            reason for item in annotated for reason in item["annotation"].get("reasons", [])
        )),
    }


@torch.no_grad()
def reconstruction_report(
    predicted: np.ndarray, truth: np.ndarray, active: np.ndarray,
    floor_z: float, soft: bool,
) -> dict:
    """Score the reconstructed path with the project's own gauges.

    ``com_rmse_m`` reproduces the definition in ``evaluation.py``.  The
    canonical deformation error is the Kabsch-gauge displacement of
    ``canonical_geometry.canonical_targets``: translation and rotation are
    removed, so what remains is shape change alone.

    The clock-adjusted figure restricts that error to the frames the
    multi-bounce envelope marks as a contact lobe.  Deformation is near zero in
    free flight, so averaging across the whole rollout dilutes exactly the
    frames the deformation model exists to get right.  The envelope is built
    from the solver COM, making the window a property of the data rather than
    of the prediction being judged.
    """
    prediction = torch.from_numpy(predicted).float()[None]
    solver = torch.from_numpy(truth).float()[None]
    mask = torch.from_numpy(active)[None]
    frame_mask = mask[:, None].expand(-1, solver.shape[1], -1)
    reference = solver[:, 1]

    truth_gauge = canonical_targets(reference, solver, mask, frame_mask)
    predicted_gauge = canonical_targets(reference, prediction, mask, frame_mask)
    radius = float(truth_gauge.radius[0])

    future = slice(2, None)
    offset = (prediction - solver)[:, future][:, :, mask[0]]
    point_rmse = float(offset.square().sum(-1).mean().sqrt())
    com_rmse = float(
        (predicted_gauge.com - truth_gauge.com)[:, future].square().sum(-1).mean().sqrt()
    )
    report = {
        "point_rmse_m": point_rmse,
        "point_rmse_normalised": point_rmse / radius,
        "com_rmse_m": com_rmse,
        "com_rmse_normalised": com_rmse / radius,
    }
    if not soft:
        return report

    deformation = (
        predicted_gauge.displacement - truth_gauge.displacement
    )[:, future][:, :, mask[0]]
    report["canonical_deformation_rmse_normalised"] = float(
        deformation.square().sum(-1).mean().sqrt()
    ) / radius
    envelope, _, _, _ = causal_com_floor_multibounce_envelope(
        truth_gauge.com, truth_gauge.radius, torch.tensor([floor_z], dtype=torch.float32),
    )
    phase = multi_bounce_envelope_phase_clock(envelope)
    lobe = envelope[0, future] > 0
    report["clock_active_frames"] = int(lobe.sum())
    report["clock_mean_phase"] = float(phase[0, future][lobe].mean()) if bool(lobe.any()) else None
    report["canonical_deformation_rmse_clock_normalised"] = (
        float(deformation[:, lobe].square().sum(-1).mean().sqrt()) / radius
        if bool(lobe.any()) else None
    )
    return report


def rollout_directories(video_root: Path):
    for prediction in sorted(video_root.rglob("rollout_*/predicted_trajectory.npz")):
        directory = prediction.parent
        parts = directory.relative_to(video_root).parts
        if len(parts) != 5 or not parts[4].startswith("rollout_"):
            continue
        split, family, uid, boundary, rollout = parts
        yield directory, split, family, uid, boundary, int(rollout.split("_")[1])


def main() -> int:
    args = parser().parse_args()
    if not 0 < args.horizon_fraction <= 1:
        raise ValueError("--horizon-fraction must lie in (0, 1]")
    if not 0 <= args.horizon_drift_quantile <= 1:
        raise ValueError("--horizon-drift-quantile must lie in [0, 1]")
    video_root = args.video_root.resolve()
    if not video_root.is_dir():
        raise FileNotFoundError(f"video root does not exist: {video_root}")
    dataset = args.dataset.resolve()
    manifest = json.loads(require_file(args.manifest, "manifest").read_text())
    rows = manifest_rows(manifest)
    samples: dict[Path, dict[str, np.ndarray]] = {}
    records, failures = [], []

    for directory, split, family, uid, boundary, rollout in rollout_directories(video_root):
        try:
            environment = rows[(split, uid)]["environments"][boundary]
            sample_path = dataset / environment["source_root"] / environment["sample"]
            if sample_path not in samples:
                with np.load(sample_path, allow_pickle=False) as loaded:
                    samples[sample_path] = {
                        "trajectory": loaded["trajectory_positions_m"],
                        "active": loaded["point_active"],
                    }
            sample = samples[sample_path]
            truth = sample["trajectory"][rollout].astype(np.float64)
            with np.load(directory / "predicted_trajectory.npz", allow_pickle=False) as loaded:
                predicted = loaded["point_positions"][0].astype(np.float64)
                active = loaded["point_active"][0, 0].astype(bool)
            if predicted.shape != truth.shape:
                raise ValueError(f"predicted shape {predicted.shape} does not match solver {truth.shape}")
            active = active & sample["active"][rollout].all(0)
            if not active.any():
                raise ValueError("no persistently active points to score")
            metrics = analyse(
                predicted, truth, active, environment["boundary_planes"], args,
            )
            if not args.skip_reconstruction:
                floor = next(
                    plane for plane in environment["boundary_planes"]
                    if plane["name"] == "floor"
                )
                metrics["reconstruction"] = reconstruction_report(
                    predicted, truth, active, float(floor["point"][2]),
                    soft=family == "soft",
                )
        except (KeyError, OSError, ValueError) as error:
            failures.append({
                "path": str(directory.relative_to(video_root)),
                "error": f"{type(error).__name__}: {error}",
            })
            continue
        records.append({
            "uid": uid,
            "split": split,
            "family": family,
            "boundary": boundary,
            "rollout": rollout,
            "cohort": rows[(split, uid)]["cohort"],
            "directory": str(directory.relative_to(video_root)),
            "videos": {
                role: str(directory.relative_to(video_root) / name)
                for role, name in VIDEO_ROLES.items() if (directory / name).is_file()
            },
            "metrics": metrics,
            "tags": [],
        })

    scores = np.asarray([item["metrics"]["long_horizon_error_normalised"] for item in records])
    if args.horizon_drift_threshold is not None:
        drift_threshold = args.horizon_drift_threshold
    elif len(scores):
        drift_threshold = float(np.quantile(scores, args.horizon_drift_quantile))
    else:
        drift_threshold = float("inf")

    def settled_ratios(side: str) -> np.ndarray:
        return np.asarray([
            item["metrics"][side]["contact_area_ratio"] for item in records
            if item["metrics"][side]["qualifies"]
        ])

    truth_ratios = settled_ratios("ground_truth_rest")
    contact_threshold = args.contact_area_ratio
    if args.calibrate_contact_quantile is not None:
        if not len(truth_ratios):
            raise ValueError("no settled solver poses are available to calibrate against")
        contact_threshold = float(np.quantile(truth_ratios, args.calibrate_contact_quantile))

    for record in records:
        metrics = record["metrics"]
        if metrics["long_horizon_error_normalised"] >= drift_threshold:
            record["tags"].append("horizon_drift")
        for side in ("prediction_rest", "ground_truth_rest"):
            rest = metrics[side]
            rest["unreasonable"] = bool(
                rest["qualifies"] and rest["contact_area_ratio"] < contact_threshold
            )
        if metrics["prediction_rest"]["unreasonable"]:
            record["tags"].append("unreasonable_resting_pose")
            if metrics["ground_truth_rest"]["unreasonable"]:
                # The solver rests the same way, so this is a dataset pose, not
                # a model failure.
                record["tags"].append("resting_pose_present_in_ground_truth")

    records.sort(key=lambda item: -item["metrics"]["long_horizon_error_normalised"])
    quantiles = [0.5, 0.75, 0.9, 0.95, 1.0]
    ratios = settled_ratios("prediction_rest")
    report = {
        "schema_version": 1,
        "model": "material_routed_deformation_directional_mvp_v4_multibounce",
        "video_root": str(video_root),
        "manifest": str(args.manifest.resolve()),
        "benchmarks": {
            "horizon_drift": {
                "definition": "mean point error over the final horizon fraction, in object radii",
                "horizon_fraction": args.horizon_fraction,
                "selection": "absolute" if args.horizon_drift_threshold is not None else "quantile",
                "quantile": args.horizon_drift_quantile,
                "threshold_normalised": drift_threshold,
            },
            "unreasonable_resting_pose": {
                "definition": "settled, floor-only contact, contact patch small next to the footprint",
                "contact_fraction_of_radius": args.contact_fraction,
                "rest_speed_fraction_of_radius": args.rest_speed_fraction,
                "contact_area_ratio_threshold": contact_threshold,
                "selection": "calibrated" if args.calibrate_contact_quantile is not None else "absolute",
                "calibration_quantile": args.calibrate_contact_quantile,
            },
        },
        "summary": {
            "analysed": len(records),
            "failed": len(failures),
            "tagged_horizon_drift": sum("horizon_drift" in item["tags"] for item in records),
            "tagged_unreasonable_resting_pose": sum(
                "unreasonable_resting_pose" in item["tags"] for item in records
            ),
            "also_unreasonable_in_ground_truth": sum(
                "resting_pose_present_in_ground_truth" in item["tags"] for item in records
            ),
            "settled_predictions": int(len(ratios)),
            "settled_ground_truth": int(len(truth_ratios)),
            "long_horizon_error_quantiles": {
                str(value): float(np.quantile(scores, value)) for value in quantiles
            } if len(scores) else {},
            "prediction_contact_area_ratio_quantiles": {
                str(value): float(np.quantile(ratios, value)) for value in quantiles
            } if len(ratios) else {},
            "ground_truth_contact_area_ratio_quantiles": {
                str(value): float(np.quantile(truth_ratios, value)) for value in [0.05, *quantiles]
            } if len(truth_ratios) else {},
        },
        "records": records,
        "failures": failures,
    }
    output = (args.output or video_root / "rollout_quality_metadata.json").resolve()
    carried = carry_annotations(output, records)
    if carried:
        report["annotation_summary"] = annotation_summary(records)
    report["summary"]["carried_annotations"] = carried
    output.write_text(json.dumps(report, indent=args.indent) + "\n")
    print(json.dumps({"output": str(output), **report["summary"]}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
