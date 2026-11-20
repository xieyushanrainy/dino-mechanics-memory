#!/usr/bin/env python3
"""Compose a predicted Kubric target with oracle trajectories for scene neighbours.

The blue target trajectory comes from a previously exported model rollout. All
other objects are red and use simulator ground truth. This is a diagnostic
visualization only: neighbour futures are not available at deployable inference.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def blender_worker(arguments: list[str]) -> None:
    import bpy

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    source, output = map(Path, arguments)
    payload = np.load(source)
    vertices = payload["vertices"]
    faces = payload["faces"]
    face_object = payload["face_object"]
    starts = payload["starts"]
    ends = payload["ends"]
    target_object = int(payload["target_object"])

    blue = bpy.data.materials.new("predicted_target_blue")
    blue.diffuse_color = (0.035, 0.36, 0.95, 1.0)
    blue.use_nodes = True
    blue_shader = blue.node_tree.nodes.get("Principled BSDF")
    blue_shader.inputs["Base Color"].default_value = (0.035, 0.36, 0.95, 1.0)
    blue_shader.inputs["Roughness"].default_value = 0.30
    blue_shader.inputs["Metallic"].default_value = 0.06

    red = bpy.data.materials.new("oracle_neighbour_red")
    red.diffuse_color = (0.92, 0.035, 0.025, 1.0)
    red.use_nodes = True
    red_shader = red.node_tree.nodes.get("Principled BSDF")
    red_shader.inputs["Base Color"].default_value = (0.92, 0.035, 0.025, 1.0)
    red_shader.inputs["Roughness"].default_value = 0.34
    red_shader.inputs["Metallic"].default_value = 0.03

    for object_index, (start, end) in enumerate(zip(starts, ends)):
        selected_faces = faces[face_object == object_index] - int(start)
        mesh = bpy.data.meshes.new(f"scene_object_{object_index:02d}")
        mesh.from_pydata(vertices[int(start):int(end)].tolist(), [], selected_faces.tolist())
        mesh.update()
        for polygon in mesh.polygons:
            polygon.use_smooth = True
        obj = bpy.data.objects.new(
            "G7 predicted target" if object_index == target_object
            else f"oracle neighbour {object_index:02d}",
            mesh,
        )
        obj.data.materials.append(blue if object_index == target_object else red)
        bpy.context.scene.collection.objects.link(obj)

    bpy.ops.object.select_all(action="SELECT")
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(output.resolve()), export_format="GLB",
        use_selection=True, export_materials="EXPORT",
    )


def sample_indices(indices: np.ndarray, maximum: int) -> np.ndarray:
    if len(indices) <= maximum:
        return indices
    positions = np.linspace(0, len(indices) - 1, maximum).round().astype(np.int64)
    return indices[positions]


def build_proxy(positions: np.ndarray, ranges: list[tuple[int, int]],
                target_object: int, output: Path, blender: Path) -> None:
    from scipy.spatial import ConvexHull

    faces = []
    face_object = []
    for object_index, (start, end) in enumerate(ranges):
        points = positions[0, start:end]
        hull = ConvexHull(points, qhull_options="QJ")
        object_faces = hull.simplices.copy()
        for index, (face, equation) in enumerate(zip(object_faces, hull.equations)):
            triangle = points[face]
            cross = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            if np.dot(cross, equation[:3]) < 0:
                object_faces[index, 1], object_faces[index, 2] = (
                    object_faces[index, 2], object_faces[index, 1]
                )
        faces.append(object_faces + start)
        face_object.append(np.full(len(object_faces), object_index, dtype=np.int32))
    with tempfile.TemporaryDirectory(prefix="kubric_scene_proxy_") as directory:
        source = Path(directory) / "scene_proxy.npz"
        np.savez_compressed(
            source,
            vertices=positions[0].astype(np.float32),
            faces=np.concatenate(faces).astype(np.int32),
            face_object=np.concatenate(face_object),
            starts=np.asarray([start for start, _ in ranges], dtype=np.int32),
            ends=np.asarray([end for _, end in ranges], dtype=np.int32),
            target_object=np.asarray(target_object, dtype=np.int32),
        )
        subprocess.run([
            str(blender), "--background", "--factory-startup",
            "--python", str(Path(__file__).resolve()), "--", "--worker",
            str(source), str(output.resolve()),
        ], check=True)


def host_main() -> None:
    import h5py
    import torch

    from experiments.kubric_multiobject_v1.kubric_data import KUBRIC_DT, KubricObjects

    parser = argparse.ArgumentParser()
    parser.add_argument("--target-trajectory", type=Path, required=True)
    parser.add_argument("--target-metadata", type=Path, required=True)
    parser.add_argument("--row", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--cache", default="runs/kubric_generic_boundary_v1/G0_scene_cloud_cache.pt")
    parser.add_argument("--points-per-neighbour", type=int, default=256)
    parser.add_argument("--contact-threshold-radius", type=float, default=0.12,
                        help="Render neighbours whose GT surface gap enters this target-radius threshold")
    parser.add_argument("--blender", type=Path,
                        default=Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    args = parser.parse_args()

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    dataset = KubricObjects(
        args.dataset, "validation", observed_frames=2,
        predict_from=payload["predict_from"], limit=0,
    )
    row = dataset.rows[args.row]
    target = np.load(args.target_trajectory)["point_positions"][1]
    record = json.loads(args.target_metadata.read_text())
    offset = np.asarray(record["visualization_xy_offset"], dtype=np.float32)
    frame_indices = np.arange(payload["predict_from"] - 2,
                              payload["predict_from"] - 2 + len(target))

    with h5py.File(row.path) as handle:
        world = handle["coords_world"][frame_indices]
        object_ids = handle["object_id"][:]
        assets = [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in handle["object_asset_id"][:]
        ]

    trajectories = [target]
    labels = [{"role": "predicted_target", "asset": row.asset,
               "source_object_index": int(row.object_index)}]
    target_proxy_index = 0
    target_truth = world[:, object_ids == row.object_index]
    target_radius = np.linalg.norm(
        target_truth[0] - target_truth[0].mean(0), axis=-1,
    ).max()
    for source_object in sorted(int(value) for value in np.unique(object_ids)
                                if int(value) >= 0 and int(value) != row.object_index):
        neighbour_truth = world[:, object_ids == source_object]
        minimum_gap = min(
            float(np.linalg.norm(
                target_truth[frame, :, None] - neighbour_truth[frame, None], axis=-1,
            ).min())
            for frame in range(len(frame_indices))
        )
        minimum_gap_radius = minimum_gap / max(float(target_radius), 1e-8)
        if minimum_gap_radius > args.contact_threshold_radius:
            continue
        point_ids = sample_indices(
            np.flatnonzero(object_ids == source_object), args.points_per_neighbour,
        )
        neighbour = world[:, point_ids].astype(np.float32, copy=True)
        neighbour[..., :2] -= offset
        trajectories.append(neighbour)
        labels.append({
            "role": "oracle_neighbour",
            "asset": assets[source_object],
            "source_object_index": source_object,
            "minimum_gt_surface_gap_radius": minimum_gap_radius,
        })

    ranges = []
    cursor = 0
    for trajectory in trajectories:
        ranges.append((cursor, cursor + trajectory.shape[1]))
        cursor += trajectory.shape[1]
    positions = np.concatenate(trajectories, axis=1)
    # A target-following x/y frame preserves all relative geometry and the
    # infinite floor plane while keeping brief contacts legible on camera.
    target_xy = positions[:, ranges[0][0]:ranges[0][1], :2].mean(1)
    positions[..., :2] -= target_xy[:, None]
    args.output.mkdir(parents=True, exist_ok=True)
    trajectory_path = args.output / "trajectory.npz"
    np.savez_compressed(
        trajectory_path,
        point_positions=positions[None].astype(np.float32, copy=False),
        point_active=np.ones((1, *positions.shape[:2]), dtype=bool),
        times=np.arange(len(positions), dtype=np.float32) * KUBRIC_DT,
    )
    metadata = {
        "save_fps": 12,
        "coordinate_system": {"floor_z_m": 0.0, "up_axis": "+Z", "units": "metres"},
        "boundary_conditions": {"floor_z_m": 0.0, "physical_colliders": ["floor"]},
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    lower = positions.min((0, 1))
    upper = positions.max((0, 1))
    scene_record = {
        "validation_row": args.row,
        "scene": str(row.scene),
        "target_color": "blue",
        "neighbour_color": "red",
        "neighbour_trajectory_source": "simulator_ground_truth_oracle",
        "deployable_inference": False,
        "objects": labels,
        "point_ranges": ranges,
        "camera_target": [float(value) for value in 0.5 * (lower + upper)],
        "camera_scale": max(4.0 * float(target_radius), 3.0),
        "camera_frame": "target-following xy; world z preserved",
        "sealed_test_used": False,
    }
    (args.output / "scene.json").write_text(json.dumps(scene_record, indent=2) + "\n")
    build_proxy(positions, ranges, target_proxy_index, args.output / "scene_proxy.glb",
                args.blender)
    print(json.dumps(scene_record, indent=2))


if __name__ == "__main__":
    values = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if values and values[0] == "--worker":
        blender_worker(values[1:])
    else:
        host_main()
