#!/usr/bin/env python3
"""Render selected, already-computed boundary-intervention conditions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import common
import run_test_boundary_intervention as boundary

VELOCITY_ARROW_COLOR = (255, 70, 30)
VELOCITY_ARROW_MIN_LENGTH = 24
VELOCITY_ARROW_MAX_LENGTH = 85
VELOCITY_STATIONARY_THRESHOLD_MPS = 0.03


EXPERIMENT = "boundary_contact_intervention_v3"


def default_conditions(environment: str, relevant_plane: str) -> list[str]:
    if environment == "floor":
        return ["floor_lowered_0.50r", "original", "floor_raised_0.50r"]
    return [
        "original",
        f"relevant_wall_{relevant_plane}_inward_0.50r",
    ]


def contact_keyframes(first_contact: int) -> tuple[int, ...]:
    if first_contact < 0:
        return (0, 1, 10, 20, 40, 60)
    frames = (0, 1, max(2, first_contact - 2), first_contact,
              min(60, first_contact + 3), min(60, first_contact + 10), 60)
    return tuple(dict.fromkeys(frames))


def full_trajectory_keyframes(first_contact: int) -> tuple[int, ...]:
    """Fixed rollout overview with contact inserted in chronological order."""
    frames = {0, 12, 24, 48, 60}
    if first_contact >= 0:
        frames.add(first_contact)
    return tuple(sorted(frames))


def rebound_keyframes(first_contact: int) -> tuple[int, ...]:
    """Six frames spanning approach, contact, and visibly separated rebound."""
    if first_contact < 0:
        raise ValueError("a contact frame is required for the rebound comparison")
    frames = (
        max(0, first_contact - 2),
        max(0, first_contact - 1),
        first_contact,
        min(common.TOTAL_FRAMES - 1, first_contact + 1),
        min(common.TOTAL_FRAMES - 1, first_contact + 4),
        min(common.TOTAL_FRAMES - 1, first_contact + 8),
    )
    return tuple(dict.fromkeys(frames))


def contact_facing_camera(plane: str) -> str:
    """Choose a side view in which motion normal to the wall is visible."""
    cameras = {
        "x_min": "left",
        "x_max": "left",
        "y_min": "front",
        "y_max": "front",
    }
    return cameras[plane]


def object_silhouette_bbox(image_path: Path) -> tuple[int, int, int, int] | None:
    """Pixel bbox of the rendered object in one frame, via a warm-vs-cool colour
    split (object material is pink/white; the box walls, floor, and sky are all
    blue-grey). Returns None if no object pixels are found (e.g. fully occluded).

    Deliberately does NOT try to localise the box wall edges: Eevee's
    translucent-glass material renders each wall as two thin overlapping edge
    lines (near and far corner) whose relative visibility flickers frame-to-frame
    with the raytracing noise, at a scale comparable to a 0.5-radius wall shift.
    Cropping around a wall edge detected this way would show rendering noise, not
    the physical boundary, so the crop is anchored on the object instead."""
    with Image.open(image_path) as opened:
        array = np.asarray(opened.convert("RGB"), dtype=np.int16)
    mask = (array[..., 0] - array[..., 2]) > 15
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def object_silhouette_centroid(image_path: Path) -> tuple[float, float] | None:
    """Pixel centroid of the same warm-vs-cool object mask used by
    object_silhouette_bbox, for placing/aiming a velocity-arrow annotation."""
    with Image.open(image_path) as opened:
        array = np.asarray(opened.convert("RGB"), dtype=np.int16)
    mask = (array[..., 0] - array[..., 2]) > 15
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _draw_arrow(draw: ImageDraw.ImageDraw, origin: tuple[float, float],
                 vector: tuple[float, float], *, color, width: int = 4, head_size: float = 11.0) -> None:
    x0, y0 = origin
    dx, dy = vector
    x1, y1 = x0 + dx, y0 + dy
    draw.line((x0, y0, x1, y1), fill=color, width=width)
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    back, side = head_size * 1.6, head_size * 0.9
    tip = (x1, y1)
    left = (x1 - ux * back + px * side, y1 - uy * back + py * side)
    right = (x1 - ux * back - px * side, y1 - uy * back - py * side)
    draw.polygon([tip, left, right], fill=color)


def draw_velocity_annotation(
    draw: ImageDraw.ImageDraw, font, *, origin_full: tuple[float, float],
    direction_full: tuple[float, float], speed_mps: float,
    crop_box: tuple[int, int, int, int], thumb_size: int, column_x: int, top_y: int,
) -> None:
    """Draws one velocity arrow (or a stationary marker) inside the thumbnail
    at (column_x, top_y), given the object's pixel centroid and a raw
    direction vector measured directly from the rendered frames (not a
    modelled 3D camera projection -- see contact_region_crop_box's docstring
    for why on-screen pixel measurements are trusted over reconstructed
    geometry here). Arrow length is clamped to a fixed visible range; the
    exact physical speed is always given as a text label instead."""
    crop_w = crop_box[2] - crop_box[0]
    crop_h = crop_box[3] - crop_box[1]
    scale_x, scale_y = thumb_size / crop_w, thumb_size / crop_h
    origin_thumb = (
        (origin_full[0] - crop_box[0]) * scale_x + column_x,
        (origin_full[1] - crop_box[1]) * scale_y + top_y,
    )
    scaled_direction = (direction_full[0] * scale_x, direction_full[1] * scale_y)
    raw_length = math.hypot(*scaled_direction)
    label = f"{speed_mps:.2f} m/s"
    if speed_mps < VELOCITY_STATIONARY_THRESHOLD_MPS or raw_length < 1e-6:
        radius = 5
        draw.ellipse(
            (origin_thumb[0] - radius, origin_thumb[1] - radius,
             origin_thumb[0] + radius, origin_thumb[1] + radius),
            outline=VELOCITY_ARROW_COLOR, width=3,
        )
        label_anchor = (origin_thumb[0] + 8, origin_thumb[1] + 8)
    else:
        draw_length = min(max(raw_length, VELOCITY_ARROW_MIN_LENGTH), VELOCITY_ARROW_MAX_LENGTH)
        unit = (scaled_direction[0] / raw_length, scaled_direction[1] / raw_length)
        head_size = max(5.0, min(13.0, draw_length * 0.3))
        _draw_arrow(draw, origin_thumb, (unit[0] * draw_length, unit[1] * draw_length),
                    color=VELOCITY_ARROW_COLOR, head_size=head_size)
        label_anchor = (origin_thumb[0] + unit[0] * draw_length + 6,
                        origin_thumb[1] + unit[1] * draw_length + 6)
    label_x = min(max(label_anchor[0], column_x + 2), column_x + thumb_size - 62)
    label_y = min(max(label_anchor[1], top_y + 2), top_y + thumb_size - 14)
    draw.rectangle((label_x - 2, label_y - 1, label_x + 60, label_y + 11), fill=(0, 0, 0))
    draw.text((label_x, label_y), label, fill=VELOCITY_ARROW_COLOR, font=font)


def contact_region_crop_box(
    frame_paths: list[Path], *, pad_factor: float = 2.6, min_crop: int = 160,
) -> tuple[int, int, int, int]:
    """A single square crop box, shared across every frame passed in, that
    tightly frames the object across its full range of motion in those frames
    (the object is where any contact/rebound is physically happening) with a
    fixed margin so nearby boundary geometry stays visible. Using one shared
    box (rather than per-frame boxes) keeps the two comparison rows and all
    keyframe columns in a strip in the same coordinate frame."""
    boxes = [object_silhouette_bbox(path) for path in frame_paths]
    boxes = [box for box in boxes if box is not None]
    if not boxes:
        raise ValueError(f"no object pixels detected in any of {len(frame_paths)} frames")
    x0 = min(box[0] for box in boxes)
    y0 = min(box[1] for box in boxes)
    x1 = max(box[2] for box in boxes)
    y1 = max(box[3] for box in boxes)
    with Image.open(frame_paths[0]) as opened:
        width, height = opened.size
    span = max(x1 - x0, y1 - y0, min_crop / pad_factor)
    half = span * pad_factor / 2.0
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half = min(half, width / 2.0, height / 2.0)
    left = min(max(cx - half, 0.0), width - 2 * half)
    top = min(max(cy - half, 0.0), height - 2 * half)
    return (int(round(left)), int(round(top)), int(round(left + 2 * half)), int(round(top + 2 * half)))


def build_highlighted_strip(
    frames_dir: Path,
    output_path: Path,
    *,
    keyframes: tuple[int, ...],
    contact_frame: int,
    title_lines: list[str],
    thumb_size: int = 256,
    crop_box: tuple[int, int, int, int] | None = None,
    velocity_arrows: dict[int, dict] | None = None,
) -> Path:
    frames = sorted(frames_dir.glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"no rendered frames under {frames_dir}")

    def frame_for(index: int) -> Path:
        if len(frames) == common.TOTAL_FRAMES:
            return frames[min(index, len(frames) - 1)]
        scaled = round(index * (len(frames) - 1) / (common.TOTAL_FRAMES - 1))
        return frames[min(max(scaled, 0), len(frames) - 1)]

    label_h = 28
    title_h = 20 * len(title_lines)
    sheet = Image.new(
        "RGB",
        (thumb_size * len(keyframes), thumb_size + label_h + title_h),
        (24, 24, 24),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for line_index, line in enumerate(title_lines):
        draw.text((4, 2 + 20 * line_index), line, fill=(230, 230, 230), font=font)
    for column, frame_index in enumerate(keyframes):
        with Image.open(frame_for(frame_index)) as opened:
            source = opened.crop(crop_box) if crop_box is not None else opened
            thumb = source.convert("RGB").resize((thumb_size, thumb_size))
        x = column * thumb_size
        sheet.paste(thumb, (x, title_h))
        if velocity_arrows and frame_index in velocity_arrows and crop_box is not None:
            spec = velocity_arrows[frame_index]
            draw_velocity_annotation(
                draw, font, origin_full=spec["origin_full"], direction_full=spec["direction_full"],
                speed_mps=spec["speed_mps"], crop_box=crop_box, thumb_size=thumb_size,
                column_x=x, top_y=title_h,
            )
        if frame_index == contact_frame:
            draw.rectangle(
                (x + 3, title_h + 3, x + thumb_size - 4, title_h + thumb_size - 4),
                outline=(255, 205, 32),
                width=7,
            )
        label = f"t={frame_index}"
        if frame_index == contact_frame:
            label += "  contact"
        draw.text(
            (x + 4, title_h + thumb_size + 4),
            label,
            fill=(255, 205, 32) if frame_index == contact_frame else (255, 255, 255),
            font=font,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def stack_strips(paths: list[Path], output: Path) -> None:
    images = [Image.open(path).convert("RGB") for path in paths]
    width = max(image.width for image in images)
    height = sum(image.height for image in images)
    sheet = Image.new("RGB", (width, height), (24, 24, 24))
    cursor = 0
    for image in images:
        sheet.paste(image, (0, cursor))
        cursor += image.height
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    for image in images:
        image.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uid", required=True)
    parser.add_argument("--environment", required=True, choices=("floor", "box"))
    parser.add_argument("--rollout", required=True, type=int)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--mode", default="overlay", choices=("mesh", "points", "overlay"))
    parser.add_argument("--resolution", default=512, type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    case_dir = common.case_dir(EXPERIMENT, "rigid", args.uid, args.environment, args.rollout, "")
    provenance_path = case_dir / "provenance.json"
    if not provenance_path.is_file():
        raise FileNotFoundError(provenance_path)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    relevant_plane = provenance["cohort_selection"]["relevant_plane"]
    conditions = args.conditions or default_conditions(args.environment, relevant_plane)
    records = {record["condition"]: record for record in provenance["conditions"]}
    shared_box_keyframes = None
    inward_box_condition = None
    if args.environment == "box":
        inward_box_condition = next(
            condition for condition in conditions if "_inward_" in condition
        )
        inward_contact = int(
            records[inward_box_condition].get("predicted_first_contact_frame", -1)
        )
        shared_box_keyframes = rebound_keyframes(inward_contact)
        camera_view = contact_facing_camera(records[inward_box_condition]["plane"])
    else:
        camera_view = "three_quarter"

    base_metadata_path = common.metadata_path_for(args.uid, args.environment)
    base_metadata = json.loads(base_metadata_path.read_text(encoding="utf-8"))
    mesh_path = common.glb_path_for_uid(args.uid)
    strips = []
    manifest = {"uid": args.uid, "environment": args.environment,
                "rollout": args.rollout, "conditions": {}}

    for condition in conditions:
        if condition not in records:
            raise KeyError(f"condition {condition!r} not found in {provenance_path}")
        record = records[condition]
        condition_dir = case_dir / condition
        trajectory_path = condition_dir / "predicted_trajectory.npz"
        render_dir = condition_dir / f"render_{camera_view}"
        video_path = render_dir / f"rollout_00_{args.mode}.mp4"

        metadata_path = base_metadata_path
        if condition != "original":
            point, normal = boundary._plane_point_normal_numpy(
                args.uid, args.environment, record["plane"]
            )
            moved_point = point + float(record["delta"]) * normal
            override = boundary.patched_metadata_for_single_wall(
                base_metadata, record["plane"], moved_point
            )
            metadata_path = condition_dir / "metadata_override.json"
            common.atomic_write_json(metadata_path, override)

        if args.overwrite or not video_path.is_file():
            render_record = common.render_case(
                trajectory_path,
                metadata_path,
                render_dir,
                mesh_path=mesh_path,
                mode=args.mode,
                resolution=args.resolution,
                source_rollout_index=args.rollout,
                camera_view=camera_view,
            )
        else:
            render_record = {
                "ok": True,
                "video_path": str(video_path),
                "frames_dir": str(render_dir / f".rollout_00_{args.mode}_frames"),
                "status": "skipped_already_rendered",
            }
        if not render_record.get("ok"):
            raise RuntimeError(render_record.get("stderr_tail", render_record))

        strip_path = condition_dir / "keyframe_strip.png"
        first_contact = int(record.get("predicted_first_contact_frame", -1))
        keyframes = (
            full_trajectory_keyframes(first_contact)
            if args.environment == "floor"
            else shared_box_keyframes
        )
        highlighted_contact = (
            first_contact
            if args.environment == "floor" or condition == inward_box_condition
            else -1
        )
        condition_title = condition
        if args.environment == "box" and condition == "original":
            condition_title = "original wall (same frames; no contact)"
        build_highlighted_strip(
            Path(render_record["frames_dir"]),
            strip_path,
            keyframes=keyframes,
            contact_frame=highlighted_contact,
            title_lines=[
                f"uid={args.uid} env={args.environment} rollout={args.rollout}",
                f"condition={condition_title} first_contact={first_contact}",
            ],
        )
        strips.append(strip_path)
        manifest["conditions"][condition] = {
            "first_contact_frame": first_contact,
            "video_path": render_record["video_path"],
            "keyframe_strip": str(strip_path),
        }

    comparison_path = case_dir / "selected_boundary_comparison.png"
    stack_strips(strips, comparison_path)
    manifest["comparison_sheet"] = str(comparison_path)
    common.atomic_write_json(case_dir / "selected_boundary_render_manifest.json", manifest)
    print(comparison_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
