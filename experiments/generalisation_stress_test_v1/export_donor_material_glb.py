#!/usr/bin/env python3
"""Bake a donor's materials onto a target GLB so the video renderer can use it.

The transplant that the appearance experiment performs lives inside the Blender
worker: it copies the donor's material node graphs onto the target meshes and
throws the donor geometry away, leaving no asset behind. The trajectory renderer
takes a GLB, so it has no way to show what DINO was actually shown.

This runs the same transplant and exports the result, so the "after" video can
carry the donor's appearance on the target's own geometry. It reuses
``transplant_donor_materials`` from the experiment's Blender worker rather than
reimplementing it, so the exported asset and the DINO render cannot drift apart.

Run with ordinary Python; it launches Blender itself.

  conda run -n mpm-dino-poc python \\
    experiments/generalisation_stress_test_v1/export_donor_material_glb.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
WORKER = EXPERIMENT_ROOT / "blender_appearance_pbr_and_projection.py"


def host_parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--target-glb", required=True, type=Path)
    value.add_argument("--donor-glb", required=True, type=Path)
    value.add_argument("--output", required=True, type=Path)
    value.add_argument("--blender", type=Path,
                       default=Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    value.add_argument("--overwrite", action="store_true")
    return value


def host_main() -> int:
    args = host_parser().parse_args()
    for label, path in (("target GLB", args.target_glb), ("donor GLB", args.donor_glb),
                        ("Blender", args.blender), ("worker", WORKER)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    output = args.output.resolve()
    if output.is_file() and not args.overwrite:
        print(json.dumps({"status": "skipped", "output": str(output)}))
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.blender.resolve()), "--background", "--factory-startup",
        "--python", str(Path(__file__).resolve()), "--",
        "--blender-worker",
        "--target-glb", str(args.target_glb.resolve()),
        "--donor-glb", str(args.donor_glb.resolve()),
        "--output", str(output),
    ]
    print("+", " ".join(command), flush=True)
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0 or not output.is_file():
        raise SystemExit(completed.returncode or 1)
    print(json.dumps({"status": "written", "output": str(output),
                      "bytes": output.stat().st_size}, indent=2))
    return 0


def worker_main(argv: list[str]) -> None:
    import importlib.util

    parser = argparse.ArgumentParser()
    parser.add_argument("--blender-worker", action="store_true")
    parser.add_argument("--target-glb", required=True)
    parser.add_argument("--donor-glb", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    import bpy

    specification = importlib.util.spec_from_file_location("appearance_worker", WORKER)
    worker = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(worker)

    worker.reset_scene()
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(args.target_glb), merge_vertices=False)
    record = worker.transplant_donor_materials(args.donor_glb)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=args.output, export_format="GLB", use_selection=True,
        export_materials="EXPORT", export_image_format="AUTO",
    )
    print(json.dumps({"transplant": record}, indent=2))


if __name__ == "__main__":
    if "--blender-worker" in sys.argv:
        worker_main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    else:
        raise SystemExit(host_main())
