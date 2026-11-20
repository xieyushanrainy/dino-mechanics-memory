#!/usr/bin/env python3
# Archived visualisation helper; not part of the supported E15d entry point.
"""Render E16g ground-truth/prediction pairs with the official Blender viewer."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RENDERER = ROOT.parent / "coderepos/DINO_VLM_sim_dataset_gen/render_trajectory_video.py"
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")


def render(record: dict, overwrite: bool = False) -> dict:
    directory = Path(record["trajectory"]).parent
    videos = []
    for rollout, name in enumerate(("ground_truth", "e16g_prediction")):
        output = directory / name
        video = output / f"rollout_{rollout:02d}_overlay.mp4"
        videos.append(video)
        if video.exists() and not overwrite:
            continue
        command = [
            sys.executable, str(RENDERER),
            "--trajectory-file", record["trajectory"],
            "--mesh-file", record["glb"],
            "--metadata-file", record["metadata"],
            "--source-rollout-index", str(record["rollout"]),
            "--rollout-index", str(rollout),
            "--output-dir", str(output),
            "--cache-dir", str(directory / ".render_cache"),
            "--blender", str(BLENDER),
            "--mesh-coordinate-mode", "fit", "--mode", "overlay",
            "--camera-view", "three_quarter",
            "--camera-target", *[str(value) for value in record["camera_target"]],
            "--camera-scale", str(record["camera_scale"]),
            "--resolution", "400", "--render-fps", "12",
            "--engine", "eevee", "--samples", "16", "--point-radius", "0.006",
        ]
        with (directory / f"render_{rollout}.log").open("w") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)

    comparison = directory / "comparison_gt_vs_e16g.mp4"
    if overwrite or not comparison.exists():
        left = (
            "drawbox=x=0:y=0:w=iw:h=42:color=black@0.65:t=fill,"
            "drawtext=text='GROUND TRUTH':fontcolor=white:fontsize=20:"
            "x=(w-text_w)/2:y=10"
        )
        right = (
            "drawbox=x=0:y=0:w=iw:h=42:color=black@0.65:t=fill,"
            "drawtext=text='E16g - DEPLOYABLE':fontcolor=white:fontsize=20:"
            "x=(w-text_w)/2:y=10"
        )
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(videos[0]), "-i", str(videos[1]),
            "-filter_complex",
            f"[0:v]{left}[l];[1:v]{right}[r];[l][r]hstack=inputs=2[v]",
            "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(comparison),
        ], check=True)
    preview = directory / "preview_contact.png"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", "2.8", "-i", str(comparison), "-frames:v", "1", str(preview),
    ], check=True)
    return {
        "cohort": record["cohort"], "uid": record["uid"],
        "video": str(comparison), "preview": str(preview),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", default="exports/dino_soft_diffusion_v1/E16g_examples/summary.json",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary_path = Path(args.summary).resolve()
    summary = json.loads(summary_path.read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(render, record, args.overwrite)
            for record in summary["examples"]
        ]
        rendered = []
        for future in concurrent.futures.as_completed(futures):
            item = future.result()
            rendered.append(item)
            print(json.dumps(item), flush=True)
    summary["renders"] = sorted(rendered, key=lambda item: (item["cohort"], item["uid"]))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
