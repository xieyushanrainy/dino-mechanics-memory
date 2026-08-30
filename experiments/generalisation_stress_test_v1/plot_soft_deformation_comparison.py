#!/usr/bin/env python3
"""Visualise canonical soft deformation against persistent-point ground truth."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


TERM3_ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = TERM3_ROOT / "dino-mechanics-memory"
EXPERIMENT_ROOT = MODEL_ROOT / "experiments" / "generalisation_stress_test_v1"
sys.path.insert(0, str(EXPERIMENT_ROOT))
import common  # noqa: E402


def canonicalise(points: np.ndarray, masks: np.ndarray, reference: np.ndarray,
                 reference_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove per-frame COM and weighted-Kabsch rotation."""
    canonical = np.full_like(points, np.nan, dtype=np.float64)
    rms = np.full(points.shape[0], np.nan, dtype=np.float64)
    for frame in range(points.shape[0]):
        valid = reference_mask & masks[frame] & np.isfinite(points[frame]).all(axis=1)
        target = points[frame, valid].astype(np.float64)
        com = target.mean(axis=0)
        centred = target - com
        source = reference[valid].astype(np.float64)
        h = source.T @ centred
        u, _, vt = np.linalg.svd(h)
        sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
        canonical[frame, valid] = (target - com) @ rotation
        residual = canonical[frame, valid] - reference[valid]
        rms[frame] = np.sqrt(np.mean(np.sum(residual * residual, axis=1)))
    return canonical, rms


def first_contact(points: np.ndarray, masks: np.ndarray, radius: float,
                  tolerance_fraction: float = 0.02) -> int:
    minimum_z = np.asarray([
        np.min(points[frame, masks[frame], 2]) for frame in range(points.shape[0])
    ])
    contacts = np.flatnonzero(minimum_z <= tolerance_fraction * radius)
    return int(contacts[0]) if len(contacts) else int(np.argmin(minimum_z))


def causal_peak_from_com(com: np.ndarray, radius: float, floor_z: float) -> int:
    """Match the causal multi-bounce clock used by the deformation branch."""
    height = (com[:, 2] - floor_z) / radius
    candidates = [
        frame for frame in range(1, len(height) - 1)
        if height[frame] <= height[frame - 1] and height[frame] < height[frame + 1]
    ]
    previous_minimum = 0
    for candidate_index, peak in enumerate(candidates):
        preceding = int(np.argmax(height[previous_minimum:peak + 1])) + previous_minimum
        next_minimum = (
            candidates[candidate_index + 1]
            if candidate_index + 1 < len(candidates) else len(height) - 1
        )
        following = int(np.argmax(height[peak:next_minimum + 1])) + peak
        drop = height[preceding] - height[peak]
        previous_minimum = peak
        if preceding < peak and following > peak and drop >= 0.01:
            return peak
    return int(np.argmin(height))


def masked_com(points: np.ndarray, masks: np.ndarray) -> np.ndarray:
    return np.stack([
        points[frame, masks[frame]].mean(axis=0) for frame in range(points.shape[0])
    ])


def prediction_path(uid: str, family: str, environment: str, rollout: int) -> Path:
    candidates = [
        MODEL_ROOT / "video" / "material_routed_directional_mvp_v4_multibounce_projected"
        / "test" / family / uid / environment / f"rollout_{rollout:02d}"
        / "predicted_trajectory.npz",
        common.case_dir("baseline", family, uid, environment, rollout, "original")
        / "predicted_trajectory.npz",
    ]
    return next((path for path in candidates if path.is_file()), candidates[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uid", default="cee94954353d4e19a388e3ed4c8e64a7")
    parser.add_argument("--family", default="soft")
    parser.add_argument("--environment", default="floor", choices=("floor", "box"))
    parser.add_argument("--rollout", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lowest-loss-csv", type=Path,
                        help="Rank held-out soft UIDs by objective and render the best UIDs.")
    parser.add_argument("--top-uids", type=int, default=1)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("../thesisphoto/success/lowest_deformation_loss"))
    args = parser.parse_args()

    if args.lowest_loss_csv:
        rows = list(csv.DictReader(args.lowest_loss_csv.open(encoding="utf-8")))
        ranked = sorted(
            (row for row in rows if row["split"] == "test" and row["environment"] == args.environment),
            key=lambda row: float(row["objective"]),
        )[:args.top_uids]
        if not ranked:
            raise ValueError("no matching held-out soft UIDs in --lowest-loss-csv")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        completed = 0
        for row in ranked:
            uid = row["uid"]
            for rollout in range(8):
                if not prediction_path(uid, "soft", args.environment, rollout).is_file():
                    continue
                output = args.output_dir / f"soft_{uid}_{args.environment}_rollout{rollout:02d}_deformation.pdf"
                command = [
                    sys.executable, str(Path(__file__).resolve()), "--uid", uid,
                    "--family", "soft", "--environment", args.environment,
                    "--rollout", str(rollout), "--output", str(output),
                ]
                subprocess.run(command, check=True)
                completed += 1
        print(f"rendered {completed} figure(s) for {len(ranked)} lowest-loss UID(s)")
        return

    with np.load(common.sample_path_for(args.uid, args.environment)) as data:
        ground_truth = data["trajectory_positions_m"][args.rollout]
        ground_truth_mask = data["point_active"][args.rollout].astype(bool)

    predicted_path = prediction_path(args.uid, args.family, args.environment, args.rollout)
    if not predicted_path.is_file():
        raise FileNotFoundError(f"prediction not found: {predicted_path}")
    with np.load(predicted_path) as data:
        predicted = data["point_positions"][0]
        predicted_mask = data["point_active"][0].astype(bool)

    with common.metadata_path_for(args.uid, args.environment).open(encoding="utf-8") as file:
        metadata = json.load(file)
    floor_z = float(metadata["coordinate_system"]["floor_z_m"])

    reference_mask = ground_truth_mask[0] & predicted_mask[0]
    reference_com = ground_truth[0, reference_mask].mean(axis=0)
    reference = ground_truth[0].astype(np.float64) - reference_com
    radius = float(np.max(np.linalg.norm(reference[reference_mask], axis=1)))

    gt_canonical, gt_rms = canonicalise(
        ground_truth, ground_truth_mask, reference, reference_mask
    )
    pred_canonical, pred_rms = canonicalise(
        predicted, predicted_mask, reference, reference_mask
    )
    gt_contact = first_contact(ground_truth, ground_truth_mask, radius)
    pred_contact = first_contact(predicted, predicted_mask, radius)
    gt_causal_peak = causal_peak_from_com(
        masked_com(ground_truth[2:], ground_truth_mask[2:]), radius, floor_z
    ) + 2
    sidecar_path = predicted_path.with_suffix(".npz.json")
    if sidecar_path.is_file():
        predicted_causal_peak = int(json.loads(sidecar_path.read_text())["causal_peak_future_frame"]) + 2
    else:
        predicted_causal_peak = causal_peak_from_com(
            masked_com(predicted[2:], predicted_mask[2:]), radius, floor_z
        ) + 2

    def phase_frames(contact: int, causal_peak: int, rms: np.ndarray) -> tuple[int, int, int, int]:
        recovery_start = min(causal_peak + 10, len(rms) - 1)
        recovery = int(recovery_start + np.nanargmin(rms[recovery_start:]))
        return max(2, contact - 1), contact, causal_peak, recovery

    gt_frames = phase_frames(gt_contact, gt_causal_peak, gt_rms)
    pred_frames = phase_frames(pred_contact, predicted_causal_peak, pred_rms)
    labels = ("Pre-contact", "First contact", "Causal peak", "Recovery")

    selected_magnitudes = []
    for canonical, masks, frames in (
        (gt_canonical, ground_truth_mask, gt_frames),
        (pred_canonical, predicted_mask, pred_frames),
    ):
        for frame in frames:
            valid = reference_mask & masks[frame]
            selected_magnitudes.append(
                np.linalg.norm(canonical[frame, valid] - reference[valid], axis=1) / radius
            )
    colour_max = float(max(np.max(values) for values in selected_magnitudes))

    all_selected = np.concatenate([
        canonical[frame, reference_mask & masks[frame]]
        for canonical, masks, frames in (
            (gt_canonical, ground_truth_mask, gt_frames),
            (pred_canonical, predicted_mask, pred_frames),
        )
        for frame in frames
    ])
    lower = np.min(all_selected, axis=0)
    upper = np.max(all_selected, axis=0)
    centre = 0.5 * (lower + upper)
    half_extent = 0.53 * float(np.max(upper - lower))

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9,
    })
    figure = plt.figure(figsize=(8.0, 4.8))
    figure.subplots_adjust(
        left=0.08, right=0.97, bottom=0.17, top=0.82, wspace=0.02, hspace=0.06,
    )
    grid = figure.add_gridspec(2, 4)
    scatter = None
    for row, (row_name, canonical, masks, rms, frames, contact) in enumerate((
        ("Ground truth", gt_canonical, ground_truth_mask, gt_rms, gt_frames, gt_contact),
        ("PhysTrace", pred_canonical, predicted_mask, pred_rms, pred_frames, pred_contact),
    )):
        for column, (frame, label) in enumerate(zip(frames, labels)):
            axis = figure.add_subplot(grid[row, column], projection="3d")
            valid = reference_mask & masks[frame]
            points = canonical[frame, valid]
            magnitude = np.linalg.norm(points - reference[valid], axis=1) / radius
            scatter = axis.scatter(
                points[:, 0], points[:, 1], points[:, 2], c=magnitude,
                cmap="magma", vmin=0.0, vmax=colour_max, s=2.0,
                linewidths=0, depthshade=False, rasterized=True,
            )
            axis.view_init(elev=22, azim=-58)
            axis.set_xlim(centre[0] - half_extent, centre[0] + half_extent)
            axis.set_ylim(centre[1] - half_extent, centre[1] + half_extent)
            axis.set_zlim(centre[2] - half_extent, centre[2] + half_extent)
            axis.set_box_aspect((1, 1, 1))
            axis.set_axis_off()
            if row == 0:
                axis.set_title(label, pad=7)
            axis.text2D(0.50, 0.93, f"$t={frame}$", transform=axis.transAxes,
                        ha="center", va="top", fontsize=8.5)
            axis.text2D(
                0.02, 0.02, f"$D/r={rms[frame] / radius:.3f}$",
                transform=axis.transAxes, color="#222222",
            )
            if column == 0:
                axis.text2D(-0.17, 0.5, row_name, transform=axis.transAxes,
                            rotation=90, va="center", ha="center", fontsize=9.5)
            if frame == contact:
                axis.patch.set_edgecolor("#d4a900")
                axis.patch.set_linewidth(1.8)

    colourbar_axis = figure.add_axes([0.31, 0.075, 0.42, 0.025])
    colourbar = figure.colorbar(scatter, cax=colourbar_axis, orientation="horizontal")
    colourbar.set_label("Canonical point displacement / object radius")
    figure.suptitle(
        f"Soft deformation: GT causal peak $t={gt_causal_peak}$; "
        f"PhysTrace causal peak $t={predicted_causal_peak}$",
        fontsize=11, y=0.965,
    )

    if args.output is None:
        args.output = Path(
            "../thesisphoto/success/"
            f"soft_{args.uid}_{args.environment}_rollout{args.rollout:02d}_deformation.pdf"
        )
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, bbox_inches="tight")
    figure.savefig(args.output.with_suffix(".png"), dpi=260, bbox_inches="tight")
    print(f"gt_frames={gt_frames} pred_frames={pred_frames} "
          f"gt_contact={gt_contact} pred_contact={pred_contact} "
          f"gt_causal_peak={gt_causal_peak} predicted_causal_peak={predicted_causal_peak}")
    print(args.output)


if __name__ == "__main__":
    main()
