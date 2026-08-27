#!/usr/bin/env python3
"""Export and render selected v4 rollouts with deterministic soft projection.

The job matrix is ``split / family / UID / {floor,box} / rollout_00..03``.
Each predicted NPZ and its renderer files live beside the final MP4 so runs
can be audited or resumed independently.  Test inference is authorized here
only because this script passes the exporter acknowledgement explicitly.

The selected deformation checkpoint was trained and validated on the floor-only
pure-soft cohort.  Box videos and rigid-object videos are therefore rendering
outputs for diagnostic extrapolation, not validation evidence for that model.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/manifests/rigid_multiboundary_v2.json"
DEFAULT_BANK_MANIFEST = ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json"
DEFAULT_RENDERER = Path("/Users/yushanxie/workspace/cgvi/term3/coderepos/DINO_VLM_sim_dataset_gen/render_trajectory_video.py")
DEFAULT_GLB_ROOT = ROOT / "new_datasets/backupsoft/v4_resimulation_bundle_150/objects"
DEFAULT_CHECKPOINT = ROOT / "runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt"
DEFAULT_VIDEO_ROOT = ROOT / "video/material_routed_directional_mvp_v4_multibounce_projected"
DEFAULT_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
DEFAULT_CACHE_ROOT = DEFAULT_VIDEO_ROOT / ".render_cache"


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", type=Path, default=ROOT / "new_datasets")
    value.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    value.add_argument(
        "--cache-root", type=Path, default=DEFAULT_CACHE_ROOT,
        help="Writable local Blender/cache workspace; never defaults to the lab /cs filesystem",
    )
    value.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    value.add_argument("--bank-manifest", type=Path, default=DEFAULT_BANK_MANIFEST)
    value.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    value.add_argument("--glb-root", type=Path, default=DEFAULT_GLB_ROOT)
    value.add_argument("--renderer", type=Path, default=DEFAULT_RENDERER)
    value.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    value.add_argument("--device", default="cuda")
    value.add_argument("--mode", choices=("points", "mesh", "overlay"), default="overlay")
    value.add_argument("--resolution", type=int, default=512)
    value.add_argument("--splits", nargs="+", choices=("validation", "test"), default=("validation", "test"))
    value.add_argument(
        "--objects-per-split", type=int,
        help="Render at most this many objects in each split, balanced across soft and rigid cohorts",
    )
    value.add_argument("--overwrite", action="store_true")
    value.add_argument("--keep-frames", action="store_true")
    return value


def require(path: Path, label: str, *, directory: bool = False) -> Path:
    path = path.resolve()
    if (not path.is_dir() if directory else not path.is_file()):
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def family(row: dict) -> str:
    return "soft" if row["cohort"] in {"soft_inclusive", "pure_soft"} else "rigid"


def chosen_rows(rows: list[dict], limit: int | None) -> list[dict]:
    if limit is None or limit >= len(rows):
        return rows
    if limit <= 0:
        raise ValueError("--objects-per-split must be positive")
    soft = [row for row in rows if family(row) == "soft"]
    rigid = [row for row in rows if family(row) == "rigid"]
    soft_count = min(len(soft), (limit + 1) // 2)
    rigid_count = min(len(rigid), limit - soft_count)
    # If one cohort is smaller, fill the remaining budget from the other.
    remaining = limit - soft_count - rigid_count
    soft_count = min(len(soft), soft_count + remaining)
    remaining = limit - soft_count - rigid_count
    rigid_count = min(len(rigid), rigid_count + remaining)
    selected = soft[:soft_count] + rigid[:rigid_count]
    return sorted(selected, key=lambda row: row["uid"])


def jobs(manifest: dict, splits: tuple[str, ...], limit: int | None):
    for split in splits:
        for row in chosen_rows(manifest["splits"][split], limit):
            for environment in ("floor", "box"):
                source = row.get("environments", {}).get(environment)
                if source is None:
                    continue
                for rollout in range(4):
                    if rollout not in source["retained_rollouts"]:
                        continue
                    yield split, row, environment, rollout, source


def run(command: list[str], environment: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=environment)


def main() -> int:
    args = parser().parse_args()
    dataset = require(args.dataset, "dataset", directory=True)
    glb_root = require(args.glb_root, "GLB root", directory=True)
    renderer = require(args.renderer, "renderer")
    blender = require(args.blender, "Blender executable")
    manifest_path = require(args.manifest, "multiboundary manifest")
    bank_manifest = require(args.bank_manifest, "bank manifest")
    checkpoint = require(args.checkpoint, "deformation checkpoint")
    manifest = json.loads(manifest_path.read_text())
    output_root = args.video_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cache_root = args.cache_root.resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src") + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    exporter = ROOT / "scripts/export_material_routed_deformation_trajectory.py"
    summary, failures = [], []
    for split, row, boundary, rollout, source in jobs(
        manifest, tuple(args.splits), args.objects_per_split,
    ):
        uid = row["uid"]
        output_dir = output_root / split / family(row) / uid / boundary / f"rollout_{rollout:02d}"
        prediction = output_dir / "predicted_trajectory.npz"
        # The supplied backupsoft bundle has textured assets for soft objects
        # only.  Rigid rows still get an exact point video when their GLB is
        # absent, which keeps the mixed-cohort batch complete.
        glb = glb_root / uid / "asset.glb"
        render_mode = args.mode if glb.is_file() else "points"
        video = output_dir / f"rollout_00_{render_mode}.mp4"
        if video.is_file() and not args.overwrite:
            summary.append({"status": "skipped", "uid": uid, "split": split, "environment": boundary, "rollout": rollout})
            continue
        metadata = dataset / source["source_root"] / source["metadata"]
        missing = [str(metadata)] if not metadata.is_file() else []
        if missing:
            failures.append({"uid": uid, "split": split, "environment": boundary, "rollout": rollout, "error": "missing input", "paths": missing})
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        export = [
            sys.executable, str(exporter), "--dataset", str(dataset), "--manifest", str(manifest_path),
            "--bank-manifest", str(bank_manifest), "--split", split, "--allow-sealed-test",
            "--checkpoint", str(checkpoint), "--uid", uid, "--environment", boundary,
            "--rollout", str(rollout), "--device", args.device, "--output", str(prediction),
        ]
        render = [
            sys.executable, str(renderer), "--trajectory-file", str(prediction),
            "--metadata-file", str(metadata), "--mode", render_mode,
            "--source-rollout-index", str(rollout), "--blender", str(blender),
            "--rollout-index", "0", "--resolution", str(args.resolution),
            "--output-dir", str(output_dir), "--cache-dir", str(cache_root),
        ]
        if render_mode in {"mesh", "overlay"}:
            render.extend(("--mesh-file", str(glb), "--mesh-coordinate-mode", "fit"))
        if args.keep_frames:
            render.append("--keep-frames")
        try:
            run(export, environment)
            run(render, environment)
            summary.append({"status": "rendered", "uid": uid, "split": split, "family": family(row), "environment": boundary, "rollout": rollout, "render_mode": render_mode, "video": str(video)})
        except subprocess.CalledProcessError as error:
            failures.append({"uid": uid, "split": split, "environment": boundary, "rollout": rollout, "error": f"command failed ({error.returncode})"})
    report = {
        "model": "material_routed_deformation_directional_mvp_v4_multibounce",
        "post_deformation_policy": "deterministic_soft_nonpenetration_projection_v1",
        "checkpoint": str(checkpoint),
        "manifest": str(manifest_path),
        "bank_manifest": str(bank_manifest),
        "requested_splits": list(args.splits),
        "completed": len([item for item in summary if item["status"] == "rendered"]),
        "skipped": len([item for item in summary if item["status"] == "skipped"]),
        "failed": len(failures),
        "status_counts": dict(Counter(item["status"] for item in summary)),
        "runs": summary,
        "failures": failures,
    }
    (output_root / "batch_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("completed", "skipped", "failed")}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
