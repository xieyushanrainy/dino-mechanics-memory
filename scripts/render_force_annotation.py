#!/usr/bin/env python3
"""Annotate the applied impulse on the first frame of a rendered rollout.

The arrow is real 3-D geometry rendered by Blender through the *same* camera the
video used, so it registers with the object rather than being drawn in screen
space.  It is rendered on its own over a transparent background and composited
onto the existing PNG frame with FFmpeg, which means this never re-renders and
never modifies the trajectory renderer.

The camera is reproduced from the render manifest that
``render_trajectory_video.py`` writes beside every video, using that renderer's
own ``setup_camera_and_lighting``.  The impulse comes from the frozen dataset
metadata: ``application_point_rest_m`` is the world-space application point of
frame zero and ``direction_unit`` is already in world coordinates.  The arrow is
drawn from its point of application outwards along the impulse, so its tail sits
on the object and its head points the way the object is pushed.

Run this file with ordinary Python; it launches Blender itself.

Example:

  python scripts/render_force_annotation.py \
    --render-manifest video/.../rollout_00/rollout_00_mesh.json \
    --trajectory-file video/.../rollout_00/predicted_trajectory.npz \
    --metadata-file new_datasets/realistic_1k/objects/UID/metadata.json \
    --source-rollout-index 0 \
    --frame video/.../rollout_00/frames/frame_00.png \
    --output video/.../rollout_00/frames/frame_00_force.png
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RENDERER = Path(
    "/Users/yushanxie/workspace/cgvi/term3/coderepos/DINO_VLM_sim_dataset_gen/render_trajectory_video.py"
)
DEFAULT_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
DEFAULT_CACHE = ROOT / "video/.render_cache"
DEFAULT_FONT = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
ARROW_COLOR = (1.0, 0.42, 0.02)
# A world-axis triad at the arrow root, so the impulse direction is readable as
# a 3-D direction rather than a 2-D screen vector. Conventional axis colours.
AXES = (
    ("X", (1.0, 0.12, 0.12), (1.0, 0.0, 0.0)),
    ("Y", (0.20, 0.85, 0.22), (0.0, 1.0, 0.0)),
    ("Z", (0.20, 0.50, 1.0), (0.0, 0.0, 1.0)),
)
# The dataset samples normalized impulse magnitudes inside this band, so the
# arrow length reads as a magnitude rather than saturating on every rollout.
NORMALIZED_FORCE_RANGE = (0.25, 1.5)


def host_parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--render-manifest", required=True, type=Path, help="JSON written beside the video")
    value.add_argument("--trajectory-file", required=True, type=Path)
    value.add_argument("--metadata-file", required=True, type=Path)
    value.add_argument("--source-rollout-index", required=True, type=int)
    value.add_argument("--frame", type=Path, help="PNG to annotate; omit to write the arrow layer only")
    value.add_argument("--output", required=True, type=Path)
    value.add_argument("--renderer", type=Path, default=DEFAULT_RENDERER)
    value.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    value.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    value.add_argument(
        "--arrow-min-radii", type=float, default=0.8,
        help="Arrow length at the smallest sampled impulse, in object radii",
    )
    value.add_argument(
        "--arrow-max-radii", type=float, default=1.6,
        help="Arrow length at the largest sampled impulse, in object radii",
    )
    value.add_argument(
        "--axis-fraction", type=float, default=0.75,
        help="Axis triad length as a fraction of the arrow length; 0 hides it",
    )
    value.add_argument("--font", type=Path, default=DEFAULT_FONT, help="TrueType font for the caption")
    value.add_argument("--no-label", action="store_true", help="Draw the arrow without the magnitude caption")
    value.add_argument("--keep-layer", action="store_true", help="Retain the transparent arrow PNG")
    return value


def worker_parser(argv: list[str]) -> argparse.Namespace:
    value = argparse.ArgumentParser()
    value.add_argument("--blender-worker", action="store_true")
    value.add_argument("--renderer", required=True, type=Path)
    value.add_argument("--layer-path", required=True, type=Path)
    value.add_argument("--camera-view", required=True)
    value.add_argument("--camera-target", required=True, type=float, nargs=3)
    value.add_argument("--camera-scale", required=True, type=float)
    value.add_argument("--resolution", required=True, type=int, nargs=2)
    value.add_argument("--engine", default="eevee")
    value.add_argument("--samples", type=int, default=32)
    value.add_argument("--anchor", required=True, type=float, nargs=3, help="Application point; the arrow tail")
    value.add_argument("--direction", required=True, type=float, nargs=3)
    value.add_argument("--length", required=True, type=float)
    value.add_argument("--shaft-radius", required=True, type=float)
    value.add_argument("--axis-length", type=float, default=0.0)

    return value.parse_args(argv)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def require_file(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def caption_filter(lines: list[str], font: Path, resolution: list[int]) -> str:
    """Overlay the arrow layer, then caption it in screen space.

    The caption is drawn by FFmpeg rather than as Blender geometry so its size
    is a fixed pixel height at any scene scale and it never occludes the object.
    """
    chain = "[0:v][1:v]overlay=0:0:format=auto"
    if not lines or not font.is_file():
        return chain
    size = max(round(0.030 * max(resolution)), 9)
    margin = max(round(0.022 * max(resolution)), 6)
    escaped = str(font).replace(":", r"\:")
    for index, line in enumerate(lines):
        text = line.replace("\\", r"\\").replace(":", r"\:").replace("'", r"\'")
        chain += (
            f",drawtext=fontfile='{escaped}':text='{text}'"
            f":fontcolor=white@0.94:fontsize={size}"
            f":box=1:boxcolor=black@0.42:boxborderw={max(size // 4, 3)}"
            f":x={margin}:y={margin + index * round(size * 1.45)}"
        )
    return chain


def load_renderer(path: Path):
    """Import the trajectory renderer as a module to share its camera rig."""
    specification = importlib.util.spec_from_file_location("render_trajectory_video", path)
    if specification is None or specification.loader is None:
        raise ImportError(f"Cannot import the trajectory renderer: {path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def impulse_record(metadata: dict, rollout_index: int) -> dict:
    rollouts = metadata.get("force", {}).get("point_force_rollouts", [])
    if not 0 <= rollout_index < len(rollouts):
        raise ValueError("--source-rollout-index is outside metadata point_force_rollouts")
    return rollouts[rollout_index]


def host_main() -> int:
    args = host_parser().parse_args()
    import numpy as np

    manifest = read_json(require_file(args.render_manifest, "render manifest"))
    metadata = read_json(require_file(args.metadata_file, "metadata"))
    renderer = require_file(args.renderer, "renderer")
    blender = require_file(args.blender, "Blender executable")
    record = impulse_record(metadata, args.source_rollout_index)
    with np.load(require_file(args.trajectory_file, "trajectory"), allow_pickle=False) as loaded:
        positions = loaded["point_positions"]
        active = loaded["point_active"][0, 0].astype(bool) if "point_active" in loaded else None
    reference = positions[0][1].astype(np.float64)
    if active is not None:
        reference = reference[active]
    radius = max(float(np.linalg.norm(reference - reference.mean(0), axis=-1).max()), 1e-6)

    anchor = np.asarray(record["application_point_rest_m"], dtype=np.float64)
    direction = np.asarray(record["direction_unit"], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        raise ValueError("metadata direction_unit is degenerate")
    direction = direction / norm
    magnitude = float(record.get("normalized_force_magnitude", 1.0))
    lower, upper = NORMALIZED_FORCE_RANGE
    span = min(max((magnitude - lower) / (upper - lower), 0.0), 1.0)
    length = radius * (args.arrow_min_radii + (args.arrow_max_radii - args.arrow_min_radii) * span)
    caption = [] if args.no_label else [
        f"impulse {record['impulse_magnitude_N_s']:.3g} N s   normalized {magnitude:.2f}",
        "direction ({:+.2f}, {:+.2f}, {:+.2f})   frame 0".format(*direction),
    ]

    cache_dir = args.cache_dir.resolve()
    for child in ("home", "xdg-cache", "xdg-config", "tmp"):
        (cache_dir / child).mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    layer = output.with_name(f"{output.stem}_arrow_layer.png")
    layer.unlink(missing_ok=True)
    resolution = manifest.get("resolution") or [512, 512]

    command = [
        str(blender), "--background", "--factory-startup",
        "--python", str(Path(__file__).resolve()), "--",
        "--blender-worker",
        "--renderer", str(renderer),
        "--layer-path", str(layer),
        "--camera-view", str(manifest["camera_view"]),
        "--camera-target", *[str(value) for value in manifest["camera_target"]],
        "--camera-scale", str(manifest["camera_scene_scale"]),
        "--resolution", *[str(value) for value in resolution],
        "--engine", str(manifest.get("engine_requested", "eevee")),
        "--anchor", *[str(value) for value in anchor],
        "--direction", *[str(value) for value in direction],
        "--length", str(length),
        "--shaft-radius", str(0.045 * radius),
        "--axis-length", str(max(args.axis_fraction, 0.0) * length),
    ]
    environment = os.environ.copy()
    environment.update({
        "HOME": str(cache_dir / "home"),
        "XDG_CACHE_HOME": str(cache_dir / "xdg-cache"),
        "XDG_CONFIG_HOME": str(cache_dir / "xdg-config"),
        "TMPDIR": str(cache_dir / "tmp"),
        "TEMP": str(cache_dir / "tmp"),
        "TMP": str(cache_dir / "tmp"),
    })
    print("+", " ".join(command), flush=True)
    completed = subprocess.run(command, env=environment, check=False)
    if completed.returncode != 0:
        return completed.returncode
    if not layer.is_file():
        raise RuntimeError("Blender exited without writing the arrow layer")

    annotation = {
        "application_point_m": anchor.tolist(),
        "direction_unit": direction.tolist(),
        "impulse_vector_N_s": record["impulse_vector_N_s"],
        "impulse_magnitude_N_s": record["impulse_magnitude_N_s"],
        "force_vector_N": record["force_vector_N"],
        "force_magnitude_N": record["force_magnitude_N"],
        "normalized_force_magnitude": magnitude,
        "application_point_id": record["application_point_id"],
        "applied_duration_s": record["applied_duration_s"],
        "object_radius_m": radius,
        "arrow_length_m": length,
        "arrow_tail_is_application_point": True,
        "axis_triad_length_m": max(args.axis_fraction, 0.0) * length,
        "axis_triad_colours": {"X": "red", "Y": "green", "Z": "blue"},
        "caption": caption,
        "camera_view": manifest["camera_view"],
        "camera_target": manifest["camera_target"],
        "camera_scene_scale": manifest["camera_scene_scale"],
        "render_manifest": str(args.render_manifest.resolve()),
        "annotated_frame": str(args.frame.resolve()) if args.frame else None,
    }
    if args.frame is None:
        shutil.move(str(layer), str(output))
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise FileNotFoundError("ffmpeg is not on PATH; it is required to composite the arrow")
        frame = require_file(args.frame, "frame")
        composite = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(frame), "-i", str(layer),
                "-filter_complex", caption_filter(caption, args.font, resolution),
                "-frames:v", "1", str(output),
            ],
            check=False,
        )
        if composite.returncode != 0 or not output.is_file():
            raise RuntimeError(f"ffmpeg failed to composite; the arrow layer remains at {layer}")
        if not args.keep_layer:
            layer.unlink(missing_ok=True)
    output.with_suffix(".json").write_text(json.dumps(annotation, indent=2) + "\n")
    print(f"Annotated frame: {output}", flush=True)
    return 0


def emission(name: str, color: tuple[float, float, float], strength: float = 1.15):
    import bpy

    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    shader = tree.nodes.new("ShaderNodeEmission")
    shader.inputs["Color"].default_value = (*color, 1.0)
    shader.inputs["Strength"].default_value = strength
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(shader.outputs["Emission"], output.inputs["Surface"])
    return material


def orient(obj, direction) -> None:
    """Point an object's +Z axis along ``direction``."""
    from mathutils import Vector

    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector(direction).to_track_quat("Z", "Y")


def rod(anchor, direction, length: float, radius: float, material) -> None:
    """Draw a cone-tipped rod running from ``anchor`` along ``direction``."""
    import bpy

    head_length = 0.30 * length
    shaft_length = max(length - head_length, 1e-5)
    shaft_centre = [anchor[axis] + direction[axis] * shaft_length * 0.5 for axis in range(3)]
    bpy.ops.mesh.primitive_cylinder_add(
        radius=radius, depth=shaft_length, vertices=24, location=shaft_centre,
    )
    shaft = bpy.context.object
    orient(shaft, direction)
    shaft.data.materials.append(material)
    head_centre = [
        anchor[axis] + direction[axis] * (shaft_length + head_length * 0.5) for axis in range(3)
    ]
    bpy.ops.mesh.primitive_cone_add(
        radius1=2.6 * radius, radius2=0.0, depth=head_length, vertices=32, location=head_centre,
    )
    head = bpy.context.object
    orient(head, direction)
    head.data.materials.append(material)


def worker_main(args: argparse.Namespace) -> None:
    import bpy

    renderer = load_renderer(args.renderer)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    anchor = tuple(args.anchor)
    direction = tuple(args.direction)
    head_length = 0.30 * args.length
    shaft_length = max(args.length - head_length, 1e-4)
    material = emission("Impulse arrow", ARROW_COLOR)

    # The tail sits on the application point and the arrow runs outwards along
    # the impulse, so it reads as a vector applied at that point.
    shaft_centre = [
        anchor[axis] + direction[axis] * shaft_length * 0.5 for axis in range(3)
    ]
    bpy.ops.mesh.primitive_cylinder_add(
        radius=args.shaft_radius, depth=shaft_length, vertices=32, location=shaft_centre,
    )
    shaft = bpy.context.object
    orient(shaft, direction)
    shaft.data.materials.append(material)

    head_centre = [
        anchor[axis] + direction[axis] * (shaft_length + head_length * 0.5) for axis in range(3)
    ]
    bpy.ops.mesh.primitive_cone_add(
        radius1=3.0 * args.shaft_radius, radius2=0.0, depth=head_length,
        vertices=48, location=head_centre,
    )
    head = bpy.context.object
    orient(head, direction)
    head.data.materials.append(material)

    if args.axis_length > 0:
        for name, colour, direction_axis in AXES:
            rod(
                anchor, direction_axis, args.axis_length,
                0.26 * args.shaft_radius, emission(f"World axis {name}", colour),
            )

    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.25 * args.shaft_radius, location=anchor)
    marker = bpy.context.object
    marker.data.materials.append(material)
    for polygon in marker.data.polygons:
        polygon.use_smooth = True

    renderer.setup_camera_and_lighting(
        args.camera_view, max(args.resolution), args.engine, args.samples,
        target=tuple(args.camera_target), scene_scale=args.camera_scale,
    )
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = args.resolution
    scene.render.film_transparent = True
    # The annotation is composited over an already tone-mapped frame, so it is
    # rendered without a view transform to keep the arrow saturated and bright.
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except TypeError:
        pass
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.compression = 35
    scene.frame_start = scene.frame_end = 1
    args.layer_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.layer_path.resolve())
    bpy.ops.render.render(write_still=True)


def blender_arguments() -> list[str] | None:
    if "--blender-worker" not in sys.argv:
        return None
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]


if __name__ == "__main__":
    worker_argv = blender_arguments()
    if worker_argv is None:
        raise SystemExit(host_main())
    worker_main(worker_parser(worker_argv))
