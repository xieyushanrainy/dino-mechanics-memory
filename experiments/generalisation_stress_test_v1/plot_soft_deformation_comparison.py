#!/usr/bin/env python3
"""Rank and visualise held-out soft trajectories by canonical deformation-location agreement."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODEL_ROOT = Path(__file__).resolve().parents[2]
PREDICTION_ROOT = (
    MODEL_ROOT / "video" / "material_routed_directional_mvp_v4_multibounce_projected" / "test" / "soft"
)
FLOOR_DATA_ROOT = MODEL_ROOT / "new_datasets" / "v4_resimulation_runs_150_floor_only_packaged" / "objects"
THESIS_OUTPUT_ROOT = MODEL_ROOT.parents[0] / "thesis" / "thesisphoto" / "success" / "soft_deformation_spatial_match"


def canonicalise(points: np.ndarray, masks: np.ndarray, reference: np.ndarray,
                 reference_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove a frame's translation and rigid rotation before measuring shape change."""
    canonical = np.full_like(points, np.nan, dtype=np.float64)
    rms = np.full(points.shape[0], np.nan, dtype=np.float64)
    for frame in range(points.shape[0]):
        valid = reference_mask & masks[frame] & np.isfinite(points[frame]).all(axis=1)
        target = points[frame, valid].astype(np.float64)
        source = reference[valid]
        centred = target - target.mean(axis=0)
        u, _, vt = np.linalg.svd(source.T @ centred)
        determinant = np.linalg.det(vt.T @ u.T)
        rotation = vt.T @ np.diag([1.0, 1.0, 1.0 if determinant >= 0 else -1.0]) @ u.T
        canonical[frame, valid] = centred @ rotation
        residual = canonical[frame, valid] - source
        rms[frame] = np.sqrt(np.mean(np.sum(residual * residual, axis=1)))
    return canonical, rms


def masked_com(points: np.ndarray, masks: np.ndarray) -> np.ndarray:
    return np.stack([points[frame, masks[frame]].mean(axis=0) for frame in range(len(points))])


def causal_peak_from_com(com: np.ndarray, radius: float, floor_z: float) -> int:
    """The first accepted COM minimum used by the causal multi-bounce clock."""
    height = (com[:, 2] - floor_z) / radius
    candidates = [
        frame for frame in range(1, len(height) - 1)
        if height[frame] <= height[frame - 1] and height[frame] < height[frame + 1]
    ]
    previous_minimum = 0
    for candidate_index, peak in enumerate(candidates):
        preceding = int(np.argmax(height[previous_minimum:peak + 1])) + previous_minimum
        following_limit = candidates[candidate_index + 1] if candidate_index + 1 < len(candidates) else len(height) - 1
        following = int(np.argmax(height[peak:following_limit + 1])) + peak
        drop = height[preceding] - height[peak]
        previous_minimum = peak
        if preceding < peak and following > peak and drop >= 0.01:
            return peak
    return int(np.argmin(height))


def first_contact(points: np.ndarray, masks: np.ndarray, radius: float, floor_z: float) -> int:
    minima = np.array([points[frame, masks[frame], 2].min() for frame in range(len(points))])
    contact = np.flatnonzero(minima <= floor_z + 0.02 * radius)
    return int(contact[0]) if len(contact) else int(minima.argmin())


def load_case(prediction_path: Path) -> dict:
    uid, environment, rollout_name = prediction_path.parents[2].name, prediction_path.parents[1].name, prediction_path.parent.name
    if environment != "floor":
        raise ValueError("this visualisation currently ranks floor trajectories only")
    rollout = int(rollout_name.rsplit("_", 1)[1])
    sample_path = FLOOR_DATA_ROOT / uid / "sample.npz"
    metadata_path = FLOOR_DATA_ROOT / uid / "metadata.json"
    with np.load(sample_path) as data:
        ground_truth = data["trajectory_positions_m"][rollout]
        gt_mask = data["point_active"][rollout].astype(bool)
    with np.load(prediction_path) as data:
        predicted = data["point_positions"][0]
        pred_mask = data["point_active"][0].astype(bool)
    floor_z = float(json.loads(metadata_path.read_text())["coordinate_system"]["floor_z_m"])
    reference_mask = gt_mask[0] & pred_mask[0]
    reference = ground_truth[0].astype(np.float64) - ground_truth[0, reference_mask].mean(axis=0)
    radius = float(np.linalg.norm(reference[reference_mask], axis=1).max())
    gt_canonical, gt_rms = canonicalise(ground_truth, gt_mask, reference, reference_mask)
    pred_canonical, pred_rms = canonicalise(predicted, pred_mask, reference, reference_mask)
    gt_peak = causal_peak_from_com(masked_com(ground_truth[2:], gt_mask[2:]), radius, floor_z) + 2
    sidecar = prediction_path.with_suffix(".npz.json")
    pred_peak = int(json.loads(sidecar.read_text())["causal_peak_future_frame"]) + 2 if sidecar.is_file() else (
        causal_peak_from_com(masked_com(predicted[2:], pred_mask[2:]), radius, floor_z) + 2
    )
    return dict(uid=uid, rollout=rollout, prediction_path=prediction_path, ground_truth=ground_truth,
                gt_mask=gt_mask, predicted=predicted, pred_mask=pred_mask, reference=reference,
                reference_mask=reference_mask, radius=radius, floor_z=floor_z, gt_canonical=gt_canonical,
                pred_canonical=pred_canonical, gt_rms=gt_rms, pred_rms=pred_rms, gt_peak=gt_peak,
                pred_peak=pred_peak)


def spatial_score(case: dict) -> dict:
    """Compare displacement magnitude at each trajectory's own causal peak."""
    valid = case["reference_mask"] & case["gt_mask"][case["gt_peak"]] & case["pred_mask"][case["pred_peak"]]
    gt = np.linalg.norm(case["gt_canonical"][case["gt_peak"], valid] - case["reference"][valid], axis=1) / case["radius"]
    pred = np.linalg.norm(case["pred_canonical"][case["pred_peak"], valid] - case["reference"][valid], axis=1) / case["radius"]
    correlation = float(np.corrcoef(gt, pred)[0, 1]) if np.std(gt) > 1e-8 and np.std(pred) > 1e-8 else -1.0
    count = max(1, int(np.ceil(0.20 * len(gt))))
    gt_top = np.argpartition(gt, -count)[-count:]
    pred_top = np.argpartition(pred, -count)[-count:]
    overlap = len(np.intersect1d(gt_top, pred_top)) / count
    return dict(location_correlation=correlation, top20_overlap=overlap,
                gt_peak_rms=float(case["gt_rms"][case["gt_peak"]] / case["radius"]),
                pred_peak_rms=float(case["pred_rms"][case["pred_peak"]] / case["radius"]),
                score=0.5 * (correlation + overlap))


def phase_frames(contact: int, peak: int, rms: np.ndarray) -> tuple[int, int, int, int]:
    recovery_start = min(peak + 10, len(rms) - 1)
    recovery = recovery_start + int(np.nanargmin(rms[recovery_start:]))
    return max(2, contact - 1), contact, peak, recovery


def render(case: dict, output: Path) -> None:
    gt_contact = first_contact(case["ground_truth"], case["gt_mask"], case["radius"], case["floor_z"])
    pred_contact = first_contact(case["predicted"], case["pred_mask"], case["radius"], case["floor_z"])
    gt_frames = phase_frames(gt_contact, case["gt_peak"], case["gt_rms"])
    pred_frames = phase_frames(pred_contact, case["pred_peak"], case["pred_rms"])
    rows = (("Ground truth", case["gt_canonical"], case["gt_mask"], case["gt_rms"], gt_frames, gt_contact),
            ("PhysTrace", case["pred_canonical"], case["pred_mask"], case["pred_rms"], pred_frames, pred_contact))
    magnitudes, coordinates = [], []
    for _, canonical, masks, _, frames, _ in rows:
        for frame in frames:
            valid = case["reference_mask"] & masks[frame]
            deformed = canonical[frame, valid]
            coordinates.append(case["reference"][valid])
            magnitudes.append(np.linalg.norm(deformed - case["reference"][valid], axis=1) / case["radius"])
    colour_max = max(float(values.max()) for values in magnitudes)
    all_points = np.concatenate(coordinates)
    centre = 0.5 * (all_points.min(axis=0) + all_points.max(axis=0))
    half_extent = 0.53 * float((all_points.max(axis=0) - all_points.min(axis=0)).max())
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9})
    figure = plt.figure(figsize=(8.0, 4.8))
    figure.subplots_adjust(left=0.08, right=0.97, bottom=0.17, top=0.82, wspace=0.02, hspace=0.06)
    grid = figure.add_gridspec(2, 4)
    labels = ("Pre-contact", "First contact", "Causal peak", "Recovery")
    scatter = None
    for row, (name, canonical, masks, rms, frames, contact) in enumerate(rows):
        for column, (frame, label) in enumerate(zip(frames, labels)):
            axis = figure.add_subplot(grid[row, column], projection="3d")
            valid = case["reference_mask"] & masks[frame]
            deformed = canonical[frame, valid]
            points = case["reference"][valid]
            magnitude = np.linalg.norm(deformed - points, axis=1) / case["radius"]
            scatter = axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=magnitude, cmap="magma",
                                   vmin=0, vmax=colour_max, s=2, linewidths=0, depthshade=False, rasterized=True)
            axis.view_init(elev=22, azim=-58)
            axis.set_xlim(centre[0] - half_extent, centre[0] + half_extent)
            axis.set_ylim(centre[1] - half_extent, centre[1] + half_extent)
            axis.set_zlim(centre[2] - half_extent, centre[2] + half_extent)
            axis.set_box_aspect((1, 1, 1)); axis.set_axis_off()
            if row == 0: axis.set_title(label, pad=7)
            axis.text2D(0.50, 0.93, f"$t={frame}$", transform=axis.transAxes, ha="center", va="top", fontsize=8.5)
            axis.text2D(0.02, 0.02, f"$D/r={rms[frame] / case['radius']:.3f}$", transform=axis.transAxes)
            if column == 0:
                axis.text2D(-0.17, 0.5, name, transform=axis.transAxes, rotation=90, va="center", ha="center", fontsize=9.5)
    colourbar = figure.colorbar(scatter, cax=figure.add_axes([0.31, 0.075, 0.42, 0.025]), orientation="horizontal")
    colourbar.set_label("Canonical point displacement / object radius")
    figure.suptitle(f"Soft deformation: GT causal peak $t={case['gt_peak']}$; PhysTrace causal peak $t={case['pred_peak']}$", fontsize=11, y=0.965)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight")
    figure.savefig(output.with_suffix(".png"), dpi=260, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", action="store_true", help="Rank all available test-floor soft rollouts.")
    parser.add_argument("--prediction", type=Path, help="Render one saved prediction.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ranking-csv", type=Path, default=THESIS_OUTPUT_ROOT / "spatial_match_ranking.csv")
    parser.add_argument("--minimum-gt-deformation", type=float, default=0.015,
                        help="Exclude near-rigid ground-truth peaks from the selection.")
    args = parser.parse_args()
    if args.rank:
        results = []
        for prediction in sorted(PREDICTION_ROOT.glob("*/floor/rollout_*/predicted_trajectory.npz")):
            case = load_case(prediction)
            result = spatial_score(case)
            if result["gt_peak_rms"] >= args.minimum_gt_deformation:
                results.append({"uid": case["uid"], "rollout": case["rollout"], "gt_peak": case["gt_peak"],
                                "pred_peak": case["pred_peak"], "prediction": str(prediction), **result})
        results.sort(key=lambda row: row["score"], reverse=True)
        args.ranking_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.ranking_csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=results[0].keys())
            writer.writeheader(); writer.writerows(results)
        for row in results[:10]: print(row)
        print(args.ranking_csv)
        return
    if args.prediction is None: parser.error("pass --rank or --prediction")
    case = load_case(args.prediction)
    output = args.output or THESIS_OUTPUT_ROOT / f"soft_{case['uid']}_floor_rollout{case['rollout']:02d}_spatial_match.pdf"
    render(case, output)
    print(output)


if __name__ == "__main__":
    main()
