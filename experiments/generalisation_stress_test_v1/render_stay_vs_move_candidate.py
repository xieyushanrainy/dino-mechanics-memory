#!/usr/bin/env python3
"""Render a single-frame contrast for an already-computed
``boundary_contact_intervention_v3`` case: the unmodified box (object keeps
moving) vs. one relevant-wall condition (object stays/rebounds after contact
with the moved wall), at a shared set of candidate frame indices so the
clearest one can be picked for the thesis figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common
import run_test_boundary_intervention as boundary
import render_boundary_intervention as strips


EXPERIMENT = "boundary_contact_intervention_v3"
VELOCITY_WINDOW_FRAMES = 2  # central-difference half-window, in trajectory frames


def velocity_arrow_spec(frames_dir: Path, trajectory_npz: Path, frame_index: int) -> dict:
    """Direction/length measured directly from the rendered frames (a raw
    pixel-centroid displacement over a small window around frame_index, not a
    reconstructed 3D camera projection -- see contact_region_crop_box's
    docstring), paired with the true physical speed (m/s) from the 3D
    trajectory for the text label."""
    data = np.load(trajectory_npz)
    points, active, times = data["point_positions"][0], data["point_active"][0], data["times"]
    total = points.shape[0]
    lo, hi = max(frame_index - VELOCITY_WINDOW_FRAMES, 0), min(frame_index + VELOCITY_WINDOW_FRAMES, total - 1)
    com_lo, com_hi = common.masked_com(points[lo], active[lo]), common.masked_com(points[hi], active[hi])
    speed_mps = float(np.linalg.norm(com_hi - com_lo) / max(times[hi] - times[lo], 1e-8))

    frames = sorted(frames_dir.glob("*.png"))
    origin = strips.object_silhouette_centroid(frames[min(frame_index, len(frames) - 1)])
    centroid_lo = strips.object_silhouette_centroid(frames[lo])
    centroid_hi = strips.object_silhouette_centroid(frames[hi])
    direction = (centroid_hi[0] - centroid_lo[0], centroid_hi[1] - centroid_lo[1])
    return {"origin_full": origin, "direction_full": direction, "speed_mps": speed_mps}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uid", required=True)
    parser.add_argument("--rollout", required=True, type=int)
    parser.add_argument("--condition", required=True,
                         help="e.g. relevant_wall_y_min_inward_0.50r")
    parser.add_argument("--frames", nargs="+", type=int, required=True,
                         help="candidate 0-based frame indices to render side by side")
    parser.add_argument("--mode", default="overlay", choices=("mesh", "points", "overlay"))
    parser.add_argument("--resolution", default=512, type=int)
    args = parser.parse_args()

    case_dir = common.case_dir(EXPERIMENT, "rigid", args.uid, "box", args.rollout, "")
    provenance = json.loads((case_dir / "provenance.json").read_text())
    records = {record["condition"]: record for record in provenance["conditions"]}
    record = records[args.condition]
    plane = record["plane"]
    delta = float(record["delta"])
    contact_frame = int(record.get("predicted_first_contact_frame", -1))
    camera_view = strips.contact_facing_camera(plane)

    metadata_path = common.metadata_path_for(args.uid, "box")
    base_metadata = json.loads(metadata_path.read_text())
    mesh_path = common.glb_path_for_uid(args.uid)

    point, normal = boundary._plane_point_normal_numpy(args.uid, "box", plane)
    moved_point = point + delta * normal
    override = boundary.patched_metadata_for_single_wall(base_metadata, plane, moved_point)
    override_path = case_dir / args.condition / "metadata_override.json"
    common.atomic_write_json(override_path, override)

    conditions = (
        ("original", metadata_path, -1, "original wall (object keeps moving)"),
        (args.condition, override_path, contact_frame,
         f"{plane} moved by {delta:+.3f}m; first_contact={contact_frame}"),
    )

    frames_dirs = {}
    for condition, meta_path, _highlight, _title in conditions:
        condition_dir = case_dir / condition
        render_dir = condition_dir / f"render_{camera_view}"
        render_record = common.render_case(
            condition_dir / "predicted_trajectory.npz", meta_path, render_dir,
            mesh_path=mesh_path, mode=args.mode, resolution=args.resolution,
            source_rollout_index=args.rollout, camera_view=camera_view,
        )
        if not render_record.get("ok"):
            raise RuntimeError(render_record.get("stderr_tail", render_record))
        frames_dirs[condition] = Path(render_record["frames_dir"])

    def frame_for(frames_dir: Path, index: int) -> Path:
        frames = sorted(frames_dir.glob("*.png"))
        return frames[min(index, len(frames) - 1)]

    crop_box = strips.contact_region_crop_box([
        frame_for(frames_dirs[condition], frame_index)
        for condition, _meta_path, _highlight, _title in conditions
        for frame_index in args.frames
    ])

    strips_to_stack = []
    for condition, _meta_path, highlight, title in conditions:
        trajectory_npz = case_dir / condition / "predicted_trajectory.npz"
        velocity_arrows = {
            frame_index: velocity_arrow_spec(frames_dirs[condition], trajectory_npz, frame_index)
            for frame_index in args.frames
        }
        strip_path = case_dir / condition / "stay_vs_move_strip.png"
        strips.build_highlighted_strip(
            frames_dirs[condition], strip_path,
            keyframes=tuple(args.frames), contact_frame=highlight,
            title_lines=[
                f"uid={args.uid} env=box rollout={args.rollout}",
                f"condition={title}",
            ],
            crop_box=crop_box,
            velocity_arrows=velocity_arrows,
        )
        strips_to_stack.append(strip_path)

    comparison = case_dir / "stay_vs_move_comparison.png"
    strips.stack_strips(strips_to_stack, comparison)
    print(comparison)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
