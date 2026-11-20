#!/usr/bin/env python3
"""Build a materialized convex-hull GLB from an exported point trajectory.

Kubric's local export has persistent object points but no original textured GLB.
This utility creates a clearly labelled visualization proxy: its vertices are a
subset of the exact first-frame points and its triangles are their convex hull.
The proxy is only render geometry; it is not used by inference or evaluation.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


def blender_worker(arguments: list[str]) -> None:
    import bpy
    import numpy as np

    source, output = map(Path, arguments)
    payload = np.load(source)
    vertices = payload["vertices"]
    faces = payload["faces"]
    mesh = bpy.data.meshes.new("Kubric point-cloud convex-hull proxy")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    obj = bpy.data.objects.new("Materialized point-cloud proxy", mesh)
    bpy.context.scene.collection.objects.link(obj)

    material = bpy.data.materials.new("bright_ceramic_blue")
    material.diffuse_color = (0.055, 0.42, 0.95, 1.0)
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (0.055, 0.42, 0.95, 1.0)
    shader.inputs["Roughness"].default_value = 0.32
    shader.inputs["Metallic"].default_value = 0.08
    obj.data.materials.append(material)

    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(output.resolve()), export_format="GLB",
        use_selection=True, export_materials="EXPORT",
    )


def host_main() -> None:
    import numpy as np
    from scipy.spatial import ConvexHull

    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollout", type=int, default=0)
    parser.add_argument("--blender", type=Path,
                        default=Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    args = parser.parse_args()
    payload = np.load(args.trajectory)
    positions = payload["point_positions"]
    if positions.ndim == 4:
        positions = positions[args.rollout]
    points = np.asarray(positions[0], dtype=np.float64)
    hull = ConvexHull(points, qhull_options="QJ")
    faces = hull.simplices.copy()
    # Qhull equations use outward normals. Make triangle winding agree so the
    # imported proxy shades consistently and casts a solid shadow.
    for index, (face, equation) in enumerate(zip(faces, hull.equations)):
        triangle = points[face]
        cross = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        if np.dot(cross, equation[:3]) < 0:
            faces[index, 1], faces[index, 2] = faces[index, 2], faces[index, 1]
    with tempfile.TemporaryDirectory(prefix="kubric_proxy_") as directory:
        intermediate = Path(directory) / "hull.npz"
        np.savez_compressed(intermediate, vertices=points.astype(np.float32),
                            faces=faces.astype(np.int32))
        subprocess.run([
            str(args.blender), "--background", "--factory-startup",
            "--python", str(Path(__file__).resolve()), "--", "--worker",
            str(intermediate), str(args.output.resolve()),
        ], check=True)
    print(args.output.resolve())


if __name__ == "__main__":
    values = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if values and values[0] == "--worker":
        blender_worker(values[1:])
    else:
        host_main()
