#!/usr/bin/env python3
"""Render Experiment A's (appearance intervention) generated point-cloud
paths to actual videos, using the same frozen Blender renderer every other
experiment in this package uses (common.render_case -> render_trajectory_video.py).

This is a thin wrapper, not a new pipeline: for a UID already processed by
run_test_appearance_intervention.py it finds every already-saved
"predictions/<condition>/<environment>_rollout_NN.npz" (one per material
condition x case; a condition whose Blender re-render or DINO regen failed
simply has no npz and is skipped here) and renders each one with
common.render_case(), exactly the call already used elsewhere in this
package. For each case it then (ffmpeg permitting) stacks all of that
case's condition videos side by side, in condition order (original,
neutral_matte_grey, metal, wood, fabric_leather, rubber), so you can watch
the SAME motion rendered under every appearance next to each other.

Caveat carried over from run_test_appearance_intervention.py's own
representative-render code: the GLB used here is the one plain,
un-retextured mesh (materials are swapped only inside the separate
Blender correspondence renders under renders/<condition>/views/, not
baked into a per-condition GLB usable for full-trajectory rendering).
So the default render mode is "points" -- the point cloud's shape/position
differs correctly per condition (that's the actual experimental signal:
does appearance change what the model predicts), but the video will not
visually show wood texture, metal color, etc. If you pass --mode mesh or
--mode overlay you'll get the object mesh in the video, but it will always
be the ORIGINAL appearance regardless of which condition's trajectory
you're rendering.

This script does NOT re-run inference and does NOT need PyTorch/MPS: it
only reads npz files already written by run_test_appearance_intervention.py
and shells out to Blender. It DOES need a real Blender install
(BLENDER_EXECUTABLE in common.py) and ffmpeg (optional, only for the
side-by-side stack), so it must be run directly on your Mac -- not through
the device_bash Linux VM bridge, which cannot execute native macOS binaries.

Usage (from this directory):
    # One UID, its first available case, all conditions present on disk
    python3 render_appearance_intervention.py --uid <uid>

    # A specific case within that UID
    python3 render_appearance_intervention.py --uid <uid> --case floor/rollout_01

    # Every case actually present for that UID
    python3 render_appearance_intervention.py --uid <uid> --all-cases

    # Every UID found on disk
    python3 render_appearance_intervention.py --all --all-cases

    # Only specific conditions, e.g. just original vs metal
    python3 render_appearance_intervention.py --uid <uid> --conditions original metal

Output layout (next to the existing provenance.json / predictions/ for each UID):
    <uid_dir>/render_appearance/<condition>/<environment>_rollout_NN/rollout_00_<mode>.mp4
    <uid_dir>/render_appearance/<condition>/<environment>_rollout_NN/keyframe_strip.png
    <uid_dir>/render_appearance/<environment>_rollout_NN_side_by_side.mp4   (all conditions present)
    <uid_dir>/render_appearance/render_manifest.json

Re-runs are cheap: an existing "<condition>/<case>/rollout_00_<mode>.mp4" is
skipped unless --overwrite is passed, since a Blender render is the slow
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
import appearance_materials  # noqa: E402

EXPERIMENT = "appearance_intervention"
CONDITION_ORDER = appearance_materials.CONDITION_ORDER  # ("original", "neutral_matte_grey", ...)
DEFAULT_MODE = "points"


def discover_uids(root: Path, *, family: str = None, uid: str = None) -> list[dict]:
    """Filesystem-driven scan for any <family>/<uid>/ directory with a
    predictions/ subfolder (i.e. at least one condition produced npz output),
    regardless of the overall run's status."""
    uids = []
    if not root.is_dir():
        return uids
    for family_dir in sorted(root.iterdir()):
        if not family_dir.is_dir() or family_dir.name.startswith("_"):
            continue
        if family is not None and family_dir.name != family:
            continue
        for uid_dir in sorted(family_dir.iterdir()):
            if not uid_dir.is_dir():
                continue
            if uid is not None and uid_dir.name != uid:
                continue
            if not (uid_dir / "predictions").is_dir():
                continue
            uids.append({"family": family_dir.name, "uid": uid_dir.name, "out_dir": uid_dir})
    return uids


def available_cases(out_dir: Path, conditions: tuple) -> list[str]:
    """Union of every 'environment_rollout_NN' npz stem present under any
    requested condition's predictions/ folder, in a stable sorted order."""
    keys = set()
    for condition in conditions:
        condition_dir = out_dir / "predictions" / condition
        if not condition_dir.is_dir():
            continue
        for npz_path in condition_dir.glob("*.npz"):
            keys.add(npz_path.stem)
    return sorted(keys)


def conditions_present(out_dir: Path, case_stem: str, conditions: tuple) -> list[str]:
    return [c for c in CONDITION_ORDER if c in conditions and (out_dir / "predictions" / c / f"{case_stem}.npz").is_file()]


def case_stem_to_environment_rollout(case_stem: str) -> tuple:
    """'floor_rollout_01' -> ('floor', 1); 'box_rollout_06' -> ('box', 6)."""
    environment, _, rollout_part = case_stem.partition("_rollout_")
    return environment, int(rollout_part)


def side_by_side(labelled_videos: list, output: Path) -> dict:
    videos = [path for _, path in labelled_videos if path.is_file()]
    if len(videos) < 2:
        return {"ok": False, "reason": f"need >=2 rendered videos to stack, have {len(videos)}"}
    cmd = ["ffmpeg", "-y"]
    for video in videos:
        cmd.extend(["-i", str(video)])
    cmd.extend(["-filter_complex", f"hstack=inputs={len(videos)}", str(output)])
    result = common.run_subprocess(cmd, timeout=300)
    if not result["ok"]:
        result["reason"] = "ffmpeg hstack failed or ffmpeg not installed; per-condition videos remain available separately"
    return result


def render_one_case(out_dir: Path, uid: str, case_stem: str, *, conditions: tuple, mode: str,
                     resolution: int, overwrite: bool, do_side_by_side: bool,
                     do_keyframe_strips: bool, timeout: int) -> dict:
    environment, rollout = case_stem_to_environment_rollout(case_stem)
    available = conditions_present(out_dir, case_stem, conditions)
    if not available:
        return {"case": case_stem, "status": "no_conditions_available", "requested": list(conditions)}

    metadata_path = common.metadata_path_for(uid, environment)
    mesh_path = common.glb_path_for_uid(uid) if mode != "points" else None

    render_records = {}
    for condition in available:
        render_dir = out_dir / "render_appearance" / condition / case_stem
        video_path = render_dir / f"rollout_00_{mode}.mp4"
        if video_path.is_file() and not overwrite:
            render_records[condition] = {"ok": True, "video_path": str(video_path), "status": "skipped_already_rendered"}
            continue
        npz_path = out_dir / "predictions" / condition / f"{case_stem}.npz"
        record = common.render_case(
            npz_path, metadata_path, render_dir,
            mesh_path=mesh_path, mode=mode, resolution=resolution,
            source_rollout_index=rollout, timeout=timeout,
        )
        render_records[condition] = record

    if do_keyframe_strips:
        for condition, record in render_records.items():
            frames_dir = record.get("frames_dir")
            if record.get("ok") and frames_dir and Path(frames_dir).is_dir():
                common.build_keyframe_strip(
                    Path(frames_dir), out_dir / "render_appearance" / condition / case_stem / "keyframe_strip.png",
                    title_lines=[f"{uid}  {case_stem}  condition={condition}"],
                )

    side_by_side_record = None
    if do_side_by_side:
        labelled = [
            (condition, Path(render_records[condition]["video_path"]))
            for condition in CONDITION_ORDER
            if condition in render_records and render_records[condition].get("ok")
        ]
        side_by_side_record = side_by_side(
            labelled, out_dir / "render_appearance" / f"{case_stem}_side_by_side.mp4",
        )

    all_ok = all(record.get("ok") for record in render_records.values())
    return {
        "case": case_stem, "status": "success" if all_ok else "partial_failure",
        "conditions_requested": list(conditions), "conditions_available": available,
        "render": {k: {kk: vv for kk, vv in v.items() if kk != "command"} for k, v in render_records.items()},
        "side_by_side": side_by_side_record,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uid")
    parser.add_argument("--family", choices=("soft", "rigid"))
    parser.add_argument("--case", help="'environment/rollout_NN', e.g. floor/rollout_01. Default: first case available.")
    parser.add_argument("--all-cases", action="store_true", help="Render every case available for the selected UID(s)")
    parser.add_argument("--all", action="store_true", help="Render every UID found on disk (combine with --all-cases for every case too)")
    parser.add_argument("--conditions", nargs="+", choices=CONDITION_ORDER, default=list(CONDITION_ORDER),
                         help="Restrict to specific material conditions (default: all present on disk)")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=("mesh", "points", "overlay"),
                         help="'points' (default) is honest about what varies per condition; "
                              "'mesh'/'overlay' render the ORIGINAL (un-retextured) GLB regardless of condition")
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--overwrite", action="store_true", help="Re-render even if a video already exists")
    parser.add_argument("--skip-side-by-side", action="store_true")
    parser.add_argument("--skip-keyframe-strips", action="store_true")
    parser.add_argument("--limit", type=int, help="Only render the first N (uid, case) combinations (smoke testing)")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-video Blender subprocess timeout, seconds")
    args = parser.parse_args()

    root = common.OUTPUT_ROOT / EXPERIMENT
    uids = discover_uids(root, family=args.family, uid=args.uid)
    if not uids:
        print(f"No matching UIDs found under {root} (run run_test_appearance_intervention.py first).", file=sys.stderr)
        return 1

    if not args.all:
        if len(uids) > 1:
            print(f"{len(uids)} UIDs match; pass --all to render every one, or narrow with "
                  f"--uid/--family. Matches:", file=sys.stderr)
            for entry in uids:
                print(f"  {entry['family']}/{entry['uid']}", file=sys.stderr)
            return 1
        uids = uids[:1]

    if not common.BLENDER_EXECUTABLE.is_file():
        print(f"[warn] Blender not found at {common.BLENDER_EXECUTABLE}; renders will fail. "
              f"This script must run on the machine with Blender installed (not the device_bash VM).", file=sys.stderr)

    jobs = []
    for entry in uids:
        case_stems = available_cases(entry["out_dir"], tuple(args.conditions))
        if not case_stems:
            print(f"[skip] {entry['family']}/{entry['uid']}: no predictions found for "
                  f"conditions={args.conditions}", file=sys.stderr)
            continue
        if args.case is not None:
            wanted_stem = args.case.replace("/", "_")
            if wanted_stem not in case_stems:
                print(f"[skip] {entry['family']}/{entry['uid']}: case {args.case!r} not found; "
                      f"available: {case_stems}", file=sys.stderr)
                continue
            selected_stems = [wanted_stem]
        elif args.all_cases:
            selected_stems = case_stems
        else:
            selected_stems = case_stems[:1]
        for stem in selected_stems:
            jobs.append((entry, stem))

    if not jobs:
        print("Nothing to render.", file=sys.stderr)
        return 1

    if args.limit:
        jobs = jobs[: args.limit]

    results = []
    for index, (entry, stem) in enumerate(jobs, 1):
        job_id = f"{entry['family']}/{entry['uid']}/{stem}"
        print(f"[{index}/{len(jobs)}] {job_id}", flush=True)
        started = time.time()
        result = render_one_case(
            entry["out_dir"], entry["uid"], stem, conditions=tuple(args.conditions), mode=args.mode,
            resolution=args.resolution, overwrite=args.overwrite, do_side_by_side=not args.skip_side_by_side,
            do_keyframe_strips=not args.skip_keyframe_strips, timeout=args.timeout,
        )
        result["elapsed_seconds"] = round(time.time() - started, 3)
        results.append({"uid": entry["uid"], "family": entry["family"], **result})
        print(f"  -> {result['status']} ({result['elapsed_seconds']}s)", flush=True)
        common.atomic_write_json(entry["out_dir"] / "render_appearance" / "render_manifest.json", {
            "manifest_updated_for_case": stem,
            "entries": [r for r in results if r["uid"] == entry["uid"]],
        })

    summary = {
        "total": len(results),
        "success": sum(1 for r in results if r["status"] == "success"),
        "partial_failure": sum(1 for r in results if r["status"] == "partial_failure"),
        "no_conditions_available": sum(1 for r in results if r["status"] == "no_conditions_available"),
    }
    common.atomic_write_json(root / "render_run_summary.json", summary)
    print(f"Done: {summary}")
    return 1 if summary["partial_failure"] or summary["no_conditions_available"] == summary["total"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
