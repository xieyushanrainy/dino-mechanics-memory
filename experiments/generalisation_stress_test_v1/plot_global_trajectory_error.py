#!/usr/bin/env python3
"""Visualise correspondence-aware error for one saved PhysTrace trajectory.

The top row shows simulated ground truth. The bottom row overlays the predicted
points, coloured by their Euclidean distance from the corresponding ground-
truth point and normalised by the observed object radius. Faint grey points in
the bottom row retain the ground-truth position for direct comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402


PREDICTION_ROOT = (
    common.REPO_ROOT
    / "video"
    / "material_routed_directional_mvp_v4_multibounce_projected"
    / "test"
)
DEFAULT_FRAMES = (5, 10, 20, 30, 45, 60)


def load_case(family: str, uid: str, environment: str, rollout: int) -> dict:
    sample_path = common.sample_path_for(uid, environment)
    prediction_path = (
        PREDICTION_ROOT
        / family
        / uid
        / environment
        / f"rollout_{rollout:02d}"
        / "predicted_trajectory.npz"
    )
    if not prediction_path.is_file():
        prediction_path = (
            common.case_dir("baseline", family, uid, environment, rollout, "original")
            / "predicted_trajectory.npz"
        )
    if not prediction_path.is_file():
        raise FileNotFoundError(f"saved prediction not found for {uid}/{environment}/rollout_{rollout:02d}")

    with np.load(sample_path) as data:
        ground_truth = data["trajectory_positions_m"][rollout].astype(np.float64)
        gt_active = data["point_active"][rollout].astype(bool)
    with np.load(prediction_path) as data:
        predicted = data["point_positions"][0].astype(np.float64)
        pred_active = data["point_active"][0].astype(bool)

    reference_mask = gt_active[0] & pred_active[0]
    reference = ground_truth[0, reference_mask]
    centre = reference.mean(axis=0)
    radius = float(np.linalg.norm(reference - centre, axis=1).max())
    return {
        "ground_truth": ground_truth,
        "gt_active": gt_active,
        "predicted": predicted,
        "pred_active": pred_active,
        "reference_mask": reference_mask,
        "radius": radius,
        "prediction_path": prediction_path,
    }


def equal_limits(ground_truth: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, float]:
    coordinates = np.concatenate((ground_truth, predicted), axis=0)
    lower = coordinates.min(axis=0)
    upper = coordinates.max(axis=0)
    centre = 0.5 * (lower + upper)
    half_extent = 0.54 * float((upper - lower).max())
    return centre, max(half_extent, 1e-6)


def render(case: dict, frames: tuple[int, ...], output: Path, title: str) -> None:
    errors = []
    for frame in frames:
        valid = case["reference_mask"] & case["gt_active"][frame] & case["pred_active"][frame]
        errors.append(
            np.linalg.norm(
                case["predicted"][frame, valid] - case["ground_truth"][frame, valid], axis=1
            )
            / case["radius"]
        )
    colour_max = max(float(error.max()) for error in errors)

    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9})
    figure = plt.figure(figsize=(10.2, 4.25))
    figure.subplots_adjust(left=0.07, right=0.98, bottom=0.18, top=0.82, wspace=0.01, hspace=0.03)
    grid = figure.add_gridspec(2, len(frames))
    scatter = None

    for column, (frame, error) in enumerate(zip(frames, errors)):
        valid = case["reference_mask"] & case["gt_active"][frame] & case["pred_active"][frame]
        ground_truth = case["ground_truth"][frame, valid]
        predicted = case["predicted"][frame, valid]
        centre, half_extent = equal_limits(ground_truth, predicted)

        for row in range(2):
            axis = figure.add_subplot(grid[row, column], projection="3d")
            if row == 0:
                axis.scatter(
                    ground_truth[:, 0], ground_truth[:, 1], ground_truth[:, 2],
                    c="#171717", s=1.5, linewidths=0, depthshade=False, rasterized=True,
                )
            else:
                axis.scatter(
                    ground_truth[:, 0], ground_truth[:, 1], ground_truth[:, 2],
                    c="#c8c8c8", s=1.2, linewidths=0, alpha=0.45,
                    depthshade=False, rasterized=True,
                )
                scatter = axis.scatter(
                    predicted[:, 0], predicted[:, 1], predicted[:, 2],
                    c=error, cmap="magma", vmin=0, vmax=colour_max,
                    s=1.8, linewidths=0, depthshade=False, rasterized=True,
                )
                rms_error = float(np.sqrt(np.mean(error ** 2)))
                axis.text2D(
                    0.5, 0.01, rf"RMS $E/r={rms_error:.3f}$",
                    transform=axis.transAxes, ha="center", va="bottom", fontsize=8,
                )

            axis.view_init(elev=22, azim=-58)
            axis.set_xlim(centre[0] - half_extent, centre[0] + half_extent)
            axis.set_ylim(centre[1] - half_extent, centre[1] + half_extent)
            axis.set_zlim(centre[2] - half_extent, centre[2] + half_extent)
            axis.set_box_aspect((1, 1, 1))
            axis.set_axis_off()
            if row == 0:
                axis.set_title(rf"$t={frame}$", pad=4)
            if column == 0:
                row_name = "Ground truth" if row == 0 else "Prediction + GT"
                axis.text2D(
                    -0.18, 0.5, row_name, transform=axis.transAxes,
                    rotation=90, va="center", ha="center", fontsize=9.5,
                )

    colourbar = figure.colorbar(
        scatter, cax=figure.add_axes([0.31, 0.075, 0.42, 0.025]), orientation="horizontal"
    )
    colourbar.set_label("Pointwise prediction error / object radius")
    figure.suptitle(title, fontsize=11, y=0.96)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight")
    figure.savefig(output.with_suffix(".png"), dpi=260, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("rigid", "soft"), default="rigid")
    parser.add_argument("--uid", default="2517de834ad7418ea367ecdacd13524c")
    parser.add_argument("--environment", choices=("floor", "box"), default="floor")
    parser.add_argument("--rollout", type=int, default=0)
    parser.add_argument("--frames", type=int, nargs="+", default=list(DEFAULT_FRAMES))
    parser.add_argument(
        "--output", type=Path,
        default=HERE / "outputs" / "global_trajectory_error" / "rigid_2517de83_floor_rollout00.pdf",
    )
    args = parser.parse_args()

    case = load_case(args.family, args.uid, args.environment, args.rollout)
    render(
        case,
        tuple(args.frames),
        args.output,
        f"Ground-truth and PhysTrace difference: {args.family}, {args.environment}, rollout {args.rollout:02d}",
    )
    print(args.output)
    print(args.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
