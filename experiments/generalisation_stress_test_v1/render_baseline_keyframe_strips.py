#!/usr/bin/env python3
"""Render only the fixed set of keyframes (common.KEYFRAMES = 0,1,5,10,20,30,45,60)
of BOTH the TEST OBJECT'S OWN ground-truth trajectory AND the frozen model's
saved prediction for the same case, and build one combined two-row keyframe
strip per case (ground truth on top, prediction below), for rollout 0, 2, and
3, across all 6 selected UIDs, both environments (floor and box).

Answers to the questions that prompted this script:
  * No, rendering a video is not required to get a keyframe strip. The external
    renderer (render_trajectory_video.py) always mux's whatever PNG frames it
    produced into an mp4 as its last step and there is no flag to skip that
    (out of scope to change -- it's third-party), but there is no requirement
    that those PNG frames come from the object's FULL 61-frame trajectory.
  * The Blender worker's frame_end is set to `len(times)` from whatever
    trajectory npz it is handed (see render_trajectory_video.py's worker_main:
    `scene.frame_end = len(times)`), and every frame index it renders is a
    direct lookup into that same npz's positions array. So handing it an npz
    that has already been subsetted down to ONLY the 8 desired keyframe indices
    makes it render exactly those 8 frames, in order -- no wasted frames, and
    the incidental mp4 it also produces is 8 frames long and simply ignored.

Ground truth is read directly from each UID's own dataset sample.npz
(trajectory_positions_m / point_active, indexed by the real rollout number) --
entirely torch-free, no harness, no model, no checkpoint, available for any
rollout index. The frozen model's prediction is NOT re-run here -- this script
never touches torch or the harness -- it simply reads an already-saved
61-frame prediction and subsets it to the same 8 keyframe indices. Two
locations are checked, in order, for each case's predicted_trajectory.npz:
  1. REPO_ROOT/video/material_routed_directional_mvp_v4_multibounce_projected/
     test/<family>/<uid>/<environment>/rollout_<NN>/predicted_trajectory.npz
     -- an existing ad hoc render batch that already covers rollout 0-3 for
     essentially all 24 eligible test UIDs (checked: 141/144 uid x env x
     rollout combinations present for rollouts 0, 2, 3).
  2. common.case_dir("baseline", family, uid, environment, rollout, "original")
     / "predicted_trajectory.npz" -- the sealed baseline harness's own output
     (run_test_baseline_visuals.py), covering only the frozen 6-UID selection
     and, as of writing, only rollouts 0-3 there too (rollout 6 is missing
     from both locations -- neither has been (re)run since rollout 6 was
     added to the frozen selection -- which is why the default rollouts below
     are 0, 2, 3 rather than including 6).
If neither location has the file for a given case, the strip's prediction row
is rendered as a labelled placeholder instead of failing the whole case, and
the case is reported with status "success_predicted_missing".

This script itself still needs a real Blender install
(common.BLENDER_EXECUTABLE) for the rendering step and must therefore run on
your Mac directly, not through the device_bash Linux VM bridge, which cannot
execute native macOS binaries.

Output is a single flat folder (no per-case nesting): each strip's filename
encodes its full config --
    <family>_<uid>_<environment>_rollout<NN>_keyframes.png
e.g. rigid_4f19436380134ceeb370bb0eb0b7a41d_box_rollout01_keyframes.png

Usage (from this directory):
    python3 render_baseline_keyframe_strips.py
    python3 render_baseline_keyframe_strips.py --uid <uid>           # one UID only
    python3 render_baseline_keyframe_strips.py --rollouts 1          # just rollout 1
    python3 render_baseline_keyframe_strips.py --environments floor  # just floor
    python3 render_baseline_keyframe_strips.py --mode points         # exact points only, no mesh
    python3 render_baseline_keyframe_strips.py --keep-scratch        # keep the intermediate frames/video

By default this only covers the 6 UIDs frozen into the sealed/authorized test
selection (common.load_selection()["selected"]). The full test-split manifest
actually has 24 eligible UIDs (12 under the "soft_inclusive" cohort, 12 under
"rigid_only"); the other 18 were part of the eligible pool but were never
chosen for the frozen selection. Nothing stops rendering their ground truth
too -- metadata_path_for/sample_path_for/glb_path_for_uid all resolve from the
raw manifest by UID alone, not from the selection file -- so pass
--all-eligible to cover all 24 (their frozen-model predictions, if any exist
on disk at all, would come from a prior ad hoc run, not the sealed baseline).
To keep the two from being mixed up, any UID outside the frozen 6 gets an
"unselected_" filename prefix and a note in its strip's title; treat those as
exploratory, not part of the sealed test set.

    python3 render_baseline_keyframe_strips.py --all-eligible          # all 24 eligible UIDs
    python3 render_baseline_keyframe_strips.py --all-eligible --uid <uid>  # one non-selected UID
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OUTPUT_DIR_NAME = "baseline_ground_truth_keyframes"
DT = 1.0 / 30.0  # every UID's metadata.json time.time_step_s in this dataset; only affects
                 # the incidental mp4's playback speed, not which frames get rendered.


def load_ground_truth_keyframes(uid: str, environment: str, rollout: int,
                                 keyframes: tuple = common.KEYFRAMES) -> tuple:
    """Reads straight from the dataset's own sample.npz (trajectory_positions_m
    [num_rollouts,61,N,3], point_active [num_rollouts,61,N]) -- no harness, no
    model, no torch. Returns (positions [len(keyframes),N,3], active [len(keyframes),N])."""
    sample_path = common.sample_path_for(uid, environment)
    with np.load(sample_path) as data:
        positions_all = data["trajectory_positions_m"][rollout]
        active_all = data["point_active"][rollout]
    indices = list(keyframes)
    return positions_all[indices], active_all[indices]


PREDICTION_VIDEO_ROOT = common.REPO_ROOT / "video" / "material_routed_directional_mvp_v4_multibounce_projected" / "test"


def _predicted_trajectory_candidates(uid: str, family: str, environment: str, rollout: int) -> list:
    """Locations checked, in order, for a case's already-saved predicted_trajectory.npz.
    See the module docstring for what each one covers."""
    return [
        PREDICTION_VIDEO_ROOT / family / uid / environment / f"rollout_{rollout:02d}" / "predicted_trajectory.npz",
        common.case_dir("baseline", family, uid, environment, rollout, "original") / "predicted_trajectory.npz",
    ]


def load_predicted_keyframes(uid: str, family: str, environment: str, rollout: int,
                              keyframes: tuple = common.KEYFRAMES):
    """Reads the frozen model's already-saved 61-frame prediction for this case
    and subsets it to the given keyframe indices. This does NOT run the model
    -- it only reads a file that must already exist on disk, checking the
    locations listed by _predicted_trajectory_candidates() in order. Returns
    (positions, active), each shaped like load_ground_truth_keyframes' return,
    or None if no saved prediction exists yet for this case at either location."""
    npz_path = next((p for p in _predicted_trajectory_candidates(uid, family, environment, rollout) if p.is_file()), None)
    if npz_path is None:
        return None
    with np.load(npz_path) as data:
        positions_all = data["point_positions"][0]  # renderer contract: [rollout=1, frame, point, xyz]
        active_all = data["point_active"][0]
    indices = list(keyframes)
    return positions_all[indices], active_all[indices]


def eligible_records() -> list:
    """All 24 UIDs eligible for the test split (12 "soft_inclusive" + 12
    "rigid_only" cohorts, per the raw manifest referenced by the selection
    file), each tagged with whether it's one of the 6 frozen into the sealed
    test selection. Family is derived from the cohort name for display/
    filename purposes only -- it plays no role in path resolution, which goes
    through the manifest by UID alone."""
    selection = common.load_selection()
    selected_uids = {record["uid"] for record in selection["selected"]}
    family_by_cohort = {"soft_inclusive": "soft", "rigid_only": "rigid"}
    records = []
    for cohort, uids in selection["eligible_uids"].items():
        family = family_by_cohort.get(cohort, cohort)
        for uid in uids:
            records.append({
                "uid": uid, "family": family, "cohort": cohort,
                "in_selection": uid in selected_uids,
            })
    return records


def build_strip_rows(rows: list, keyframes: tuple, out_path: Path, title: str, thumb_size: int = 256) -> None:
    """rows: list of {"label": str, "frames_dir": Path|None, "note": str|None}.
    A row with frames_dir=None is drawn as a single labelled placeholder band
    (used when a prediction hasn't been rendered yet for this case) instead of
    raising -- the rest of the strip (e.g. ground truth) still gets built."""
    label_h = 18
    tick_h = 20
    title_h = 20
    width = thumb_size * len(keyframes)
    height = title_h + len(rows) * (label_h + thumb_size + tick_h)
    sheet = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((4, 2), title, fill=(230, 230, 230), font=font)
    y = title_h
    for row in rows:
        draw.text((4, y + 2), row["label"], fill=(190, 215, 255), font=font)
        y += label_h
        frames_dir = row.get("frames_dir")
        if frames_dir is not None:
            frames = sorted(Path(frames_dir).glob("frame_*.png"))
            if len(frames) != len(keyframes):
                raise RuntimeError(
                    f"expected exactly {len(keyframes)} rendered frames (one per keyframe), "
                    f"found {len(frames)} in {frames_dir}"
                )
            for column, (frame_path, keyframe) in enumerate(zip(frames, keyframes)):
                with Image.open(frame_path) as opened:
                    thumbnail = opened.convert("RGB").resize((thumb_size, thumb_size))
                x = column * thumb_size
                sheet.paste(thumbnail, (x, y))
                draw.text((x + 4, y + thumb_size + 2), f"t={keyframe}", fill=(255, 255, 255), font=font)
        else:
            draw.rectangle([0, y, width, y + thumb_size], fill=(48, 32, 32))
            note = row.get("note") or "not available"
            draw.text((10, y + thumb_size // 2 - 6), note, fill=(255, 190, 190), font=font)
        y += thumb_size + tick_h
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def _render_subset(positions: np.ndarray, active: np.ndarray, *, metadata_path: Path, mesh_path,
                    mode: str, resolution: int, scratch_dir: Path, name: str, source_rollout_index: int,
                    timeout: int) -> dict:
    tmp_npz = scratch_dir / f"{name}_trajectory.npz"
    common.save_renderer_npz(tmp_npz, positions, active, dt=DT)
    render_dir = scratch_dir / f"render_{name}"
    return common.render_case(
        tmp_npz, metadata_path, render_dir,
        mesh_path=mesh_path, mode=mode, resolution=resolution,
        source_rollout_index=source_rollout_index, keep_frames=True, timeout=timeout,
    )


def render_metadata_path(uid: str, environment: str, metadata_path: Path,
                         scratch_dir: Path) -> Path:
    """Return metadata that makes manifest-defined box colliders visible.

    Some soft-object packages record the six box planes only in the frozen
    manifest.  The external renderer expects an equivalent physical-container
    flag in metadata.  Build that renderer-only metadata in scratch space
    without modifying the packaged dataset.
    """
    if environment != "box":
        return metadata_path

    source = common.environment_source(uid, environment)
    planes = {plane["name"]: plane for plane in source.get("boundary_planes", [])}
    required = {"floor", "x_min", "x_max", "y_min", "y_max", "z_max"}
    missing = sorted(required - set(planes))
    if missing:
        raise ValueError(f"box manifest entry for {uid} is missing planes: {missing}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    boundary = dict(metadata.get("boundary_conditions") or {})
    boundary.update({
        "floor_z_m": float(planes["floor"]["point"][2]),
        "normalization_cube_is_physical_container": True,
        "normalization_cube_bounds_m": {
            "lower": [
                float(planes["x_min"]["point"][0]),
                float(planes["y_min"]["point"][1]),
                float(planes["floor"]["point"][2]),
            ],
            "upper": [
                float(planes["x_max"]["point"][0]),
                float(planes["y_max"]["point"][1]),
                float(planes["z_max"]["point"][2]),
            ],
        },
        "physical_colliders": [
            "floor", "x_lower", "x_upper", "y_lower", "y_upper", "z_upper",
        ],
    })
    metadata["boundary_conditions"] = boundary
    output = scratch_dir / "renderer_metadata.json"
    common.atomic_write_json(output, metadata)
    return output


def render_one(uid: str, family: str, environment: str, rollout: int, *, in_selection: bool, mode: str,
               resolution: int, scratch_root: Path, output_dir: Path, keep_scratch: bool, overwrite: bool,
               timeout: int) -> dict:
    prefix = "" if in_selection else "unselected_"
    safe_name = f"{prefix}{family}_{uid}_{environment}_rollout{rollout:02d}"
    out_path = output_dir / f"{safe_name}_keyframes.png"
    if out_path.is_file() and not overwrite:
        return {"case": safe_name, "status": "skipped_already_done", "output": str(out_path)}

    mesh_path = common.glb_path_for_uid(uid) if mode != "points" else None
    scratch_dir = scratch_root / safe_name
    metadata_path = render_metadata_path(
        uid, environment, common.metadata_path_for(uid, environment), scratch_dir,
    )

    gt_positions, gt_active = load_ground_truth_keyframes(uid, environment, rollout)
    gt_record = _render_subset(
        gt_positions, gt_active, metadata_path=metadata_path, mesh_path=mesh_path, mode=mode,
        resolution=resolution, scratch_dir=scratch_dir, name="ground_truth", source_rollout_index=rollout,
        timeout=timeout,
    )
    if not gt_record.get("ok"):
        return {"case": safe_name, "status": "render_failed", "which": "ground_truth",
                "render": {k: v for k, v in gt_record.items() if k != "command"}}

    predicted = load_predicted_keyframes(uid, family, environment, rollout)
    predicted_frames_dir = None
    predicted_note = None
    prediction_available = predicted is not None
    if predicted is None:
        predicted_note = (f"frozen-model prediction not found for rollout {rollout:02d} in either "
                           f"known location -- see _predicted_trajectory_candidates()")
    else:
        pred_positions, pred_active = predicted
        pred_record = _render_subset(
            pred_positions, pred_active, metadata_path=metadata_path, mesh_path=mesh_path, mode=mode,
            resolution=resolution, scratch_dir=scratch_dir, name="predicted", source_rollout_index=rollout,
            timeout=timeout,
        )
        if not pred_record.get("ok"):
            return {"case": safe_name, "status": "render_failed", "which": "predicted",
                    "render": {k: v for k, v in pred_record.items() if k != "command"}}
        predicted_frames_dir = Path(pred_record["frames_dir"])

    selection_note = "" if in_selection else "  [NOT part of the frozen/sealed test selection]"
    rows = [
        {"label": "ground truth (test object)", "frames_dir": Path(gt_record["frames_dir"])},
        {"label": "predicted (frozen model)", "frames_dir": predicted_frames_dir, "note": predicted_note},
    ]
    build_strip_rows(
        rows, common.KEYFRAMES, out_path,
        title=f"{family}/{uid}  {environment}  rollout_{rollout:02d}  "
              f"(keyframes {list(common.KEYFRAMES)}){selection_note}",
    )
    if not keep_scratch:
        shutil.rmtree(scratch_dir, ignore_errors=True)
    status = "success" if prediction_available else "success_predicted_missing"
    return {"case": safe_name, "status": status, "output": str(out_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollouts", type=int, nargs="+", default=[0, 2, 3])
    parser.add_argument("--environments", nargs="+", default=["floor", "box"], choices=("floor", "box"))
    parser.add_argument("--uid", help="Restrict to one UID (default: all 6 in the frozen selection, or all 24 eligible with --all-eligible)")
    parser.add_argument("--all-eligible", action="store_true",
                         help="Cover all 24 eligible test-split UIDs (12 soft_inclusive + 12 rigid_only), not just "
                              "the frozen 6-UID selection. UIDs outside the frozen selection get an 'unselected_' "
                              "filename prefix and a note in the strip title so they can't be mistaken for the "
                              "sealed test set.")
    parser.add_argument("--mode", default="overlay", choices=("mesh", "points", "overlay"))
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--output-dir", type=Path,
                        help="Write strips to this folder instead of the default run output folder")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-scratch", action="store_true",
                         help="Keep each case's intermediate Blender frames/video instead of deleting them after the strip is built")
    parser.add_argument("--timeout", type=int, default=600, help="Per-case Blender subprocess timeout, seconds (8 frames renders fast)")
    args = parser.parse_args()

    if args.all_eligible:
        records = eligible_records()
    else:
        selection = common.load_selection()
        records = [dict(r, in_selection=True) for r in selection["selected"]]

    if args.uid:
        records = [r for r in records if r["uid"] == args.uid]
        if not records:
            if not args.all_eligible and args.uid in {r["uid"] for r in eligible_records()}:
                print(f"uid {args.uid!r} is an eligible test UID but is outside the frozen 6-UID "
                      f"selection; pass --all-eligible to include it.", file=sys.stderr)
            else:
                print(f"uid {args.uid!r} is not an eligible test-split UID.", file=sys.stderr)
            return 1

    output_dir = args.output_dir.resolve() if args.output_dir else common.OUTPUT_ROOT / OUTPUT_DIR_NAME
    scratch_root = output_dir / "_render_scratch"

    if not common.BLENDER_EXECUTABLE.is_file():
        print(f"[warn] Blender not found at {common.BLENDER_EXECUTABLE}; renders will fail. "
              f"Run this on your Mac directly, not the device_bash VM.", file=sys.stderr)

    jobs = [
        (record["uid"], record["family"], environment, rollout, record.get("in_selection", True))
        for record in records
        for environment in args.environments
        for rollout in args.rollouts
    ]

    results = []
    for index, (uid, family, environment, rollout, in_selection) in enumerate(jobs, 1):
        tag = "" if in_selection else " [unselected]"
        print(f"[{index}/{len(jobs)}] {family} {uid} {environment} rollout {rollout}{tag}", flush=True)
        result = render_one(
            uid, family, environment, rollout, in_selection=in_selection, mode=args.mode,
            resolution=args.resolution, scratch_root=scratch_root, output_dir=output_dir,
            keep_scratch=args.keep_scratch, overwrite=args.overwrite, timeout=args.timeout,
        )
        results.append(result)
        print(f"  -> {result['status']}", flush=True)

    if not args.keep_scratch:
        shutil.rmtree(scratch_root, ignore_errors=True)

    summary = {
        "total": len(results),
        "success": sum(1 for r in results if r["status"] == "success"),
        "success_predicted_missing": sum(1 for r in results if r["status"] == "success_predicted_missing"),
        "skipped_already_done": sum(1 for r in results if r["status"] == "skipped_already_done"),
        "render_failed": sum(1 for r in results if r["status"] == "render_failed"),
    }
    common.atomic_write_json(output_dir / "run_summary.json", summary)
    print(f"Done: {summary}")
    print(f"Output folder: {output_dir}")
    return 1 if summary["render_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
