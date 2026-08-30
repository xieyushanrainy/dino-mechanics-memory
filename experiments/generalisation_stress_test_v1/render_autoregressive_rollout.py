#!/usr/bin/env python3
"""Render Experiment C's (autoregressive rollout) generated point-cloud paths
to actual videos, using the same frozen Blender renderer every other
experiment in this package uses (common.render_case -> render_trajectory_video.py).

This is a thin wrapper, not a new pipeline: for a case already produced by
run_test_autoregressive_rollout.py it finds every "{method}_trajectory.npz"
file that is actually on disk (ground_truth, one_shot, teacher_forced,
fixed_reference, re_anchored -- whichever ones succeeded; a method that
failed during rollout, e.g. re_anchored's known MPS float64 bug, simply has
no npz and is skipped here rather than erroring) and renders each one with
common.render_case(), exactly the call already used by
run_test_baseline_visuals.py. It then (ffmpeg permitting) stacks all of a
case's rendered videos side by side into one comparison video, and builds a
per-method keyframe contact sheet, purely for convenience.

This script does NOT re-run inference and does NOT need PyTorch/MPS: it only
reads npz files already written by run_test_autoregressive_rollout.py and
shells out to Blender. It DOES need a real Blender install (BLENDER_EXECUTABLE
in common.py) and ffmpeg (optional, only for the side-by-side stack), so it
must be run directly on your Mac -- not through the device_bash Linux VM
bridge, which cannot execute native macOS binaries.

Usage (from this directory, any python3 with numpy -- the mpm-dino-poc
conda env is fine and is NOT required just for this script):
    # One specific case, all methods present on disk
    python3 render_autoregressive_rollout.py --uid <uid> --environment box --rollout 1

    # Every case found on disk
    python3 render_autoregressive_rollout.py --all

    # Only specific methods, e.g. just ground truth vs one_shot
    python3 render_autoregressive_rollout.py --all --methods ground_truth one_shot

    # Skip the side-by-side stack (still renders each method individually)
    python3 render_autoregressive_rollout.py --all --skip-side-by-side

Output layout (next to the existing provenance.json / *_trajectory.npz for
each case):
    <case_dir>/render_<method>/rollout_00_<mode>.mp4      (per method)
    <case_dir>/keyframe_strip_<method>.png                (per method)
    <case_dir>/side_by_side_all_methods.mp4               (all methods present)
    <case_dir>/render_manifest.json                       (what ran, ok/fail per method)

Re-runs are cheap: an existing "<case_dir>/render_<method>/rollout_00_<mode>.mp4"
is skipped unless --overwrite is passed, since a Blender render is the slow
part of this whole package.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

EXPERIMENT = "autoregressive_rollout"
METHOD_ORDER = ("ground_truth", "one_shot", "teacher_forced", "fixed_reference", "re_anchored")
DEFAULT_MODE = "overlay"


def discover_cases(root: Path, *, family: str = None, environment: str = None,
                    uid: str = None, rollout: int = None) -> list[dict]:
    """Filesystem-driven scan, same convention as visualize_autoregressive_rollout.py:
    any rollout_XX/ directory with provenance.json is a case, regardless of
    whether it belongs to the currently-frozen rollout selection."""
    cases = []
    if not root.is_dir():
        return cases
    for family_dir in sorted(root.iterdir()):
        if not family_dir.is_dir() or family_dir.name.startswith("_"):
            continue
        if family is not None and family_dir.name != family:
            continue
        for uid_dir in sorted(family_dir.iterdir()):
            if uid is not None and uid_dir.name != uid:
                continue
            for env_dir in sorted(uid_dir.iterdir()):
                if environment is not None and env_dir.name != environment:
                    continue
                for rollout_dir in sorted(env_dir.iterdir()):
                    if not rollout_dir.name.startswith("rollout_"):
                        continue
                    try:
                        rollout_index = int(rollout_dir.name.split("_")[1])
                    except (IndexError, ValueError):
                        continue
                    if rollout is not None and rollout_index != rollout:
                        continue
                    if not (rollout_dir / "provenance.json").is_file():
                        continue
                    cases.append({
                        "family": family_dir.name, "uid": uid_dir.name,
                        "environment": env_dir.name, "rollout": rollout_index,
                        "case_dir": rollout_dir,
                    })
    return cases


def methods_present(case_dir: Path, requested: tuple) -> list[str]:
    return [m for m in METHOD_ORDER if m in requested and (case_dir / f"{m}_trajectory.npz").is_file()]


def side_by_side(labelled_videos: list, output: Path) -> dict:
    """Generalisation of run_test_baseline_visuals.py's _try_side_by_side to
    N videos: ffmpeg hstack of every method's rendered video, in
    METHOD_ORDER, left to right."""
    videos = [path for _, path in labelled_videos if path.is_file()]
    if len(videos) < 2:
        return {"ok": False, "reason": f"need >=2 rendered videos to stack, have {len(videos)}"}
    cmd = ["ffmpeg", "-y"]
    for video in videos:
        cmd.extend(["-i", str(video)])
    cmd.extend(["-filter_complex", f"hstack=inputs={len(videos)}", str(output)])
    result = common.run_subprocess(cmd, timeout=300)
    if not result["ok"]:
        result["reason"] = "ffmpeg hstack failed or ffmpeg not installed; per-method videos remain available separately"
    return result


def render_one_case(case: dict, *, methods: tuple, mode: str, resolution: int,
                     overwrite: bool, do_side_by_side: bool, do_keyframe_strips: bool,
                     timeout: int) -> dict:
    case_dir = case["case_dir"]
    uid, family, environment, rollout = case["uid"], case["family"], case["environment"], case["rollout"]
    case_id = f"{family}/{uid}/{environment}/rollout_{rollout:02d}"
    available = methods_present(case_dir, methods)
    if not available:
        return {"case_id": case_id, "status": "no_methods_available", "requested": list(methods)}

    metadata_path = common.metadata_path_for(uid, environment)
    glb_path = common.glb_path_for_uid(uid)

    render_records = {}
    for method in available:
        render_dir = case_dir / f"render_{method}"
        video_path = render_dir / f"rollout_00_{mode}.mp4"
        if video_path.is_file() and not overwrite:
            render_records[method] = {"ok": True, "video_path": str(video_path), "status": "skipped_already_rendered"}
            continue
        npz_path = case_dir / f"{method}_trajectory.npz"
        record = common.render_case(
            npz_path, metadata_path, render_dir,
            mesh_path=glb_path, mode=mode, resolution=resolution,
            source_rollout_index=rollout, timeout=timeout,
        )
        render_records[method] = record

    if do_keyframe_strips:
        for method, record in render_records.items():
            frames_dir = record.get("frames_dir")
            if record.get("ok") and frames_dir and Path(frames_dir).is_dir():
                common.build_keyframe_strip(
                    Path(frames_dir), case_dir / f"keyframe_strip_{method}.png",
                    title_lines=[f"{case_id}  method={method}"],
                )

    side_by_side_record = None
    if do_side_by_side:
        labelled = [
            (method, Path(render_records[method]["video_path"]))
            for method in METHOD_ORDER
            if method in render_records and render_records[method].get("ok")
        ]
        side_by_side_record = side_by_side(labelled, case_dir / "side_by_side_all_methods.mp4")

    manifest = {
        "case_id": case_id, "mode": mode, "resolution": resolution,
        "methods_requested": list(methods), "methods_available": available,
        "render": {k: {kk: vv for kk, vv in v.items() if kk != "command"} for k, v in render_records.items()},
        "side_by_side": side_by_side_record,
    }
    common.atomic_write_json(case_dir / "render_manifest.json", manifest)

    all_ok = all(record.get("ok") for record in render_records.values())
    return {"case_id": case_id, "status": "success" if all_ok else "partial_failure", "manifest": manifest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uid")
    parser.add_argument("--family", choices=("soft", "rigid"))
    parser.add_argument("--environment", choices=("floor", "box"))
    parser.add_argument("--rollout", type=int)
    parser.add_argument("--all", action="store_true", help="Render every case found on disk matching the filters above")
    parser.add_argument("--methods", nargs="+", choices=METHOD_ORDER, default=list(METHOD_ORDER),
                         help="Restrict to specific methods (default: all present on disk)")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=("mesh", "points", "overlay"))
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true", help="Re-render even if a video already exists")
    parser.add_argument("--skip-side-by-side", action="store_true")
    parser.add_argument("--skip-keyframe-strips", action="store_true")
    parser.add_argument("--limit", type=int, help="Only render the first N cases (smoke testing)")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-video Blender subprocess timeout, seconds")
    args = parser.parse_args()

    root = common.OUTPUT_ROOT / EXPERIMENT
    cases = discover_cases(root, family=args.family, environment=args.environment,
                            uid=args.uid, rollout=args.rollout)
    if not cases:
        print(f"No matching cases found under {root} (run run_test_autoregressive_rollout.py first).", file=sys.stderr)
        return 1

    if not args.all:
        if len(cases) > 1:
            print(f"{len(cases)} cases match; pass --all to render every one, or narrow with "
                  f"--uid/--family/--environment/--rollout. Matches:", file=sys.stderr)
            for case in cases:
                print(f"  {case['family']}/{case['uid']}/{case['environment']}/rollout_{case['rollout']:02d}", file=sys.stderr)
            return 1
        cases = cases[:1]

    if args.limit:
        cases = cases[: args.limit]

    if not common.BLENDER_EXECUTABLE.is_file():
        print(f"[warn] Blender not found at {common.BLENDER_EXECUTABLE}; renders will fail. "
              f"This script must run on the machine with Blender installed (not the device_bash VM).", file=sys.stderr)

    results = []
    for index, case in enumerate(cases, 1):
        case_id = f"{case['family']}/{case['uid']}/{case['environment']}/rollout_{case['rollout']:02d}"
        print(f"[{index}/{len(cases)}] {case_id}", flush=True)
        started = time.time()
        result = render_one_case(
            case, methods=tuple(args.methods), mode=args.mode, resolution=args.resolution,
            overwrite=args.overwrite, do_side_by_side=not args.skip_side_by_side,
            do_keyframe_strips=not args.skip_keyframe_strips, timeout=args.timeout,
        )
        result["elapsed_seconds"] = round(time.time() - started, 3)
        results.append(result)
        print(f"  -> {result['status']} ({result['elapsed_seconds']}s)", flush=True)

    summary = {
        "total": len(results),
        "success": sum(1 for r in results if r["status"] == "success"),
        "partial_failure": sum(1 for r in results if r["status"] == "partial_failure"),
        "no_methods_available": sum(1 for r in results if r["status"] == "no_methods_available"),
    }
    common.atomic_write_json(root / "render_run_summary.json", summary)
    print(f"Done: {summary}")
    return 1 if summary["partial_failure"] or summary["no_methods_available"] == summary["total"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
