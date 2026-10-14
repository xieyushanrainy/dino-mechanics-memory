#!/usr/bin/env python3
"""Render C1 gallery trajectories with the official realistic-1k renderer."""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="c1_visualisation/artifacts/gallery_manifest.json")
    parser.add_argument("--output", default="c1_visualisation/renders")
    parser.add_argument(
        "--renderer",
        default="/Users/yushanxie/workspace/cgvi/term3/coderepos/"
                "DINO_VLM_sim_dataset_gen/render_trajectory_video.py",
    )
    parser.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    parser.add_argument("--objects", default="new_datasets/backupsoft/v4_resimulation_bundle_150/objects")
    parser.add_argument(
        "--reference-videos", default="video/material_routed_directional_mvp_v4_multibounce_projected",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument(
        "--limit", type=int, default=0,
        help="render only the first N manifest records (useful for a smoke test)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    output = Path(args.output).resolve()
    cache = Path("c1_visualisation/.render_cache").resolve()
    objects = Path(args.objects).resolve()
    reference_root = Path(args.reference_videos).resolve()
    jobs = []
    records = manifest["records"][:args.limit] if args.limit else manifest["records"]
    for record in records:
        root = (
            output / record["split"] / "rigid" / record["uid"]
            / record["boundary"] / f"r{record['rollout']}"
        )
        reference_json = (
            reference_root / record["split"] / "rigid" / record["uid"]
            / record["boundary"] / f"rollout_{record['rollout']:02d}"
            / "rollout_00_mesh.json"
        )
        camera = json.loads(reference_json.read_text())
        for mode in ("mesh", "points"):
            destination = root / mode / f"rollout_00_{mode}.mp4"
            if destination.exists() and not args.overwrite:
                continue
            command = [
                "python", args.renderer,
                "--trajectory-file", record["trajectory"],
                "--mesh-file", str(objects / record["uid"] / "asset.glb"),
                "--metadata-file", record["metadata"],
                "--source-rollout-index", str(record["source_rollout"]),
                "--uid", f"c1_{record['uid']}",
                "--mesh-coordinate-mode", "fit",
                "--mode", mode,
                "--camera-view", camera["camera_view"],
                "--camera-target", *[str(value) for value in camera["camera_target"]],
                "--camera-scale", str(camera["camera_scene_scale"]),
                "--resolution", str(args.resolution),
                "--render-fps", "30",
                "--engine", "eevee",
                "--point-radius", "0.0035",
                "--output-dir", str(root / mode),
                "--cache-dir", str(cache),
                "--blender", args.blender,
            ]
            jobs.append((record["scene"], mode, command))

    def render(job):
        scene, mode, command = job
        completed = subprocess.run(
            command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        return scene, mode, completed.returncode, completed.stdout[-3000:]

    failed = []
    completed_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(render, job) for job in jobs]
        for future in as_completed(futures):
            scene, mode, code, log = future.result()
            completed_count += 1
            if code:
                failed.append({"scene": scene, "mode": mode, "log": log})
            print(
                f"rendered {completed_count}/{len(jobs)}: {scene} {mode} "
                f"{'ok' if code == 0 else 'FAILED'}",
                flush=True,
            )
    if failed:
        report = output / "render_failures.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(failed, indent=2) + "\n")
        raise RuntimeError(f"{len(failed)} renders failed; see {report}")
    print(json.dumps({"requested": len(jobs), "failed": 0, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
