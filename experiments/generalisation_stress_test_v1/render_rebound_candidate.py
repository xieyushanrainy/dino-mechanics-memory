#!/usr/bin/env python3
"""Render a selected result from ``search_box_rebound_candidates.py``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common
import run_test_boundary_intervention as boundary
import render_boundary_intervention as strips


EXPERIMENT = "boundary_rebound_candidate_search_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uid", required=True)
    parser.add_argument("--rollout", required=True, type=int)
    parser.add_argument("--mode", default="overlay", choices=("mesh", "points", "overlay"))
    parser.add_argument("--resolution", default=512, type=int)
    args = parser.parse_args()

    root = common.OUTPUT_ROOT / EXPERIMENT / "rigid" / args.uid / "box" / f"rollout_{args.rollout:02d}"
    result_path = common.OUTPUT_ROOT / EXPERIMENT / "candidate_results.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))["records"]
    record = next(
        item for item in results
        if item.get("uid") == args.uid and item.get("rollout") == args.rollout
    )
    if not record.get("clear_rebound_candidate"):
        raise ValueError("the selected rollout is not a qualified rebound candidate")

    plane = record["plane"]
    radius = float(record["radius"])
    inward = f"relevant_wall_{plane}_inward_0.50r"
    contact = int(record["inward_first_contact_frame"])
    keyframes = strips.rebound_keyframes(contact)
    camera_view = strips.contact_facing_camera(plane)
    metadata = json.loads(common.metadata_path_for(args.uid, "box").read_text(encoding="utf-8"))
    mesh_path = common.glb_path_for_uid(args.uid)
    point, normal = boundary._plane_point_normal_numpy(args.uid, "box", plane)
    override = boundary.patched_metadata_for_single_wall(
        metadata, plane, point + 0.50 * radius * normal
    )
    override_path = root / inward / "metadata_override.json"
    common.atomic_write_json(override_path, override)

    conditions = (
        ("original", common.metadata_path_for(args.uid, "box"), -1,
         "original wall (same frames; no contact or reversal)"),
        (inward, override_path, contact,
         f"wall moved inward by 0.50r; first contact={contact}"),
    )

    frames_dirs = {}
    for condition, metadata_path, _highlighted_contact, _title in conditions:
        condition_dir = root / condition
        render_dir = condition_dir / f"render_{camera_view}"
        render_record = common.render_case(
            condition_dir / "predicted_trajectory.npz", metadata_path, render_dir,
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
        for condition, _metadata_path, _highlighted_contact, _title in conditions
        for frame_index in keyframes
    ])

    strips_to_stack = []
    for condition, _metadata_path, highlighted_contact, title in conditions:
        condition_dir = root / condition
        strip_path = condition_dir / "rebound_keyframe_strip.png"
        strips.build_highlighted_strip(
            frames_dirs[condition], strip_path,
            keyframes=keyframes, contact_frame=highlighted_contact,
            title_lines=[
                f"uid={args.uid} env=box rollout={args.rollout}",
                f"condition={title}",
            ],
            crop_box=crop_box,
        )
        strips_to_stack.append(strip_path)

    comparison = root / "selected_rebound_comparison.png"
    strips.stack_strips(strips_to_stack, comparison)
    print(comparison)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
