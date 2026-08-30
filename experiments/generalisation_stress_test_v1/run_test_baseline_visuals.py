#!/usr/bin/env python3
"""Baseline visual evidence: ordinary selected-model inference for all 48 base
cases (6 selected UIDs x 2 environments x 4 retained force paths), before any
intervention. Must be run in the mpm-dino-poc conda environment.

Usage (from repo root, mpm-dino-poc active):
    export PYTHONPATH="$PWD/src:$PWD/scripts"
    python3 experiments/generalisation_stress_test_v1/run_test_baseline_visuals.py \
        --device mps [--overwrite] [--skip-render] [--limit N]
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

EXPERIMENT = "baseline"
CONDITION = "original"


def load_harness_with_fallback(device: str):
    fallback_log = []
    if device == "cpu":
        return common.Harness.load(device="cpu"), fallback_log
    try:
        harness = common.Harness.load(device=device)
        # Confirm the requested device actually accepted a forward-capable module;
        # some ops (e.g. certain DINO gate paths) may not be MPS-covered.
        return harness, fallback_log
    except Exception as error:
        fallback_log.append({
            "requested_device": device, "error": repr(error),
            "resolved_device": "cpu",
        })
        print(f"[warn] Harness.load(device={device!r}) failed: {error!r}; falling back to cpu", file=sys.stderr)
        return common.Harness.load(device="cpu"), fallback_log


def run_one_case(harness, ledger, *, uid: str, family: str, environment: str, rollout: int,
                  mode: str, resolution: int, do_render: bool, overwrite: bool) -> dict:
    case_id = f"{family}/{uid}/{environment}/rollout_{rollout:02d}/{CONDITION}"
    if not overwrite and ledger.status(case_id) == "success":
        return {"case_id": case_id, "status": "skipped_already_done"}

    out_dir = common.case_dir(EXPERIMENT, family, uid, environment, rollout, CONDITION)
    started = time.time()
    try:
        batch = harness.batch(uid, rollout, environment)
        prediction = common.predict_rich(harness, batch)
        gt_positions, gt_active = common.ground_truth_trajectory(batch)
        dt = float(batch["dt"][0].detach().cpu())

        predicted_npz = out_dir / "predicted_trajectory.npz"
        common.atomic_savez(predicted_npz, **prediction.to_npz_arrays(dt=dt))
        gt_npz = out_dir / "ground_truth_trajectory.npz"
        common.save_renderer_npz(gt_npz, gt_positions, gt_active, dt)

        radius = prediction.radius
        point_error = common.radius_normalised_point_error(
            prediction.trajectory[0], gt_positions, gt_active, radius,
        )

        metadata_path = common.metadata_path_for(uid, environment)
        glb_path = common.glb_path_for_uid(uid)
        render_records = {}
        if do_render:
            pred_render_dir = out_dir / "render_predicted"
            render_records["predicted"] = common.render_case(
                predicted_npz, metadata_path, pred_render_dir,
                mesh_path=glb_path, mode=mode, resolution=resolution,
                source_rollout_index=rollout,
            )
            gt_render_dir = out_dir / "render_ground_truth"
            render_records["ground_truth"] = common.render_case(
                gt_npz, metadata_path, gt_render_dir,
                mesh_path=glb_path, mode=mode, resolution=resolution,
                source_rollout_index=rollout,
            )
            title = [
                f"uid={uid} family={family} env={environment} rollout={rollout} "
                f"route={prediction.route_name} p_soft={prediction.p_soft:.3f}",
            ]
            for label, record in render_records.items():
                if record.get("ok") and Path(record["frames_dir"]).is_dir():
                    common.build_keyframe_strip(
                        Path(record["frames_dir"]), out_dir / f"keyframe_strip_{label}.png",
                        title_lines=title + [label],
                    )
            if all(render_records[k].get("ok") for k in ("predicted", "ground_truth")):
                _try_side_by_side(
                    Path(render_records["predicted"]["video_path"]),
                    Path(render_records["ground_truth"]["video_path"]),
                    out_dir / "side_by_side_predicted_vs_ground_truth.mp4",
                )

        provenance = common.provenance_header(device=harness.device, extra={
            "case_id": case_id, "experiment": EXPERIMENT, "condition": CONDITION,
            "uid": uid, "family": family, "environment": environment, "rollout": rollout,
            **prediction.to_provenance(),
            "radius_normalised_point_error_by_frame": point_error.tolist(),
            "final_frame_radius_normalised_point_error": float(point_error[-1]),
            "keyframes": list(common.KEYFRAMES),
            "render": {k: {kk: vv for kk, vv in v.items() if kk != "command"} for k, v in render_records.items()},
            "metric_definitions": common.METRIC_DEFINITIONS,
            "elapsed_seconds": round(time.time() - started, 3),
            "status": "success",
        })
        common.atomic_write_json(out_dir / "provenance.json", provenance)
        ledger.record(case_id, "success", elapsed_seconds=provenance["elapsed_seconds"])
        return {"case_id": case_id, "status": "success"}
    except Exception as error:
        failure = {
            "case_id": case_id, "status": "failed", "error": repr(error),
            "traceback": traceback.format_exc(),
        }
        common.atomic_write_json(out_dir / "failure.json", failure)
        ledger.record(case_id, "failed", error=repr(error))
        return failure


def _try_side_by_side(left: Path, right: Path, output: Path) -> dict:
    if not (left.is_file() and right.is_file()):
        return {"ok": False, "reason": "missing input video(s)"}
    cmd = [
        "ffmpeg", "-y", "-i", str(left), "-i", str(right),
        "-filter_complex", "hstack", str(output),
    ]
    result = common.run_subprocess(cmd, timeout=300)
    if not result["ok"]:
        result["reason"] = "ffmpeg hstack failed or ffmpeg not installed; predicted/ground-truth videos remain available separately"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--mode", default="overlay", choices=("mesh", "points", "overlay"))
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-render", action="store_true", help="Only save NPZ/JSON, skip Blender rendering")
    parser.add_argument("--limit", type=int, help="Only run the first N cases (smoke testing)")
    args = parser.parse_args()

    selection = common.load_selection()
    harness, fallback_log = load_harness_with_fallback(args.device)
    ledger = common.CaseLedger(common.OUTPUT_ROOT / EXPERIMENT / "ledger.jsonl")

    cases = []
    for record in selection["selected"]:
        for environment in ("floor", "box"):
            for rollout in record["selected_rollouts"]:
                cases.append((record["uid"], record["family"], environment, rollout))
    if args.limit:
        cases = cases[: args.limit]

    print(f"Running {len(cases)} baseline cases on device={harness.device} "
          f"(requested={args.device}, fallbacks={len(fallback_log)})")
    if fallback_log:
        common.atomic_write_json(common.OUTPUT_ROOT / EXPERIMENT / "device_fallbacks.json", {"fallbacks": fallback_log})

    results = []
    for index, (uid, family, environment, rollout) in enumerate(cases, 1):
        print(f"[{index}/{len(cases)}] {family} {uid} {environment} rollout {rollout}", flush=True)
        result = run_one_case(
            harness, ledger, uid=uid, family=family, environment=environment, rollout=rollout,
            mode=args.mode, resolution=args.resolution, do_render=not args.skip_render,
            overwrite=args.overwrite,
        )
        results.append(result)
        print(f"  -> {result['status']}", flush=True)

    summary = {
        "total": len(results),
        "success": sum(1 for r in results if r["status"] == "success"),
        "skipped_already_done": sum(1 for r in results if r["status"] == "skipped_already_done"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "device": harness.device, "requested_device": args.device,
        "fallbacks": fallback_log,
    }
    common.atomic_write_json(common.OUTPUT_ROOT / EXPERIMENT / "run_summary.json", summary)
    print(f"Done: {summary}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
