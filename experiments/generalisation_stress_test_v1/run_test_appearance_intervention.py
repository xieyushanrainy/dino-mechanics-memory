#!/usr/bin/env python3
"""Experiment A: appearance intervention.

For each selected UID, retextures the object's GLB through six material
conditions (original, neutral matte grey, metal, wood, fabric/leather,
rubber), regenerates point-aligned DINO features from freshly rendered PBR
views for each condition, and re-runs inference across that UID's eight
(environment, rollout) cases with the DINO array swapped in. Geometry,
transforms, cameras, lighting, resolution, sampled points, visibility masks
and point-to-pixel coordinates are held fixed; only material appearance and
its downstream DINO/route/retrieval/deformation effects vary. This is a
counterfactual appearance-sensitivity test, not a resimulation, and must not
be read as recovered physical parameters (see plan Section "Experiment A").

Must be run in the mpm-dino-poc conda environment, with Blender available at
the configured path. DINO extraction runs on CPU with float32 compute
(DINOv2-small has no MPS path), independent of --device for model inference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import appearance_materials  # noqa: E402
import dino_regen  # noqa: E402

EXPERIMENT = "appearance_intervention"
BLENDER_SCRIPT = Path(__file__).resolve().parent / "blender_appearance_pbr_and_projection.py"
REPRODUCTION_THRESHOLD = 0.10
CANONICAL_ROLLOUT_FOR_CORRESPONDENCE = 0

APPEARANCE_METRIC_DEFINITIONS = {
    "route_transition": "original route_name -> this condition's route_name",
    "retrieved_uid_jaccard_vs_original": "see common.METRIC_DEFINITIONS.jaccard_overlap, top-3 retrieved UID sets",
    "mean_pointwise_dino_cosine_distance_vs_original": "see common.METRIC_DEFINITIONS",
    "com_trajectory_change_by_frame": "||com_condition-com_original||/radius, per frame",
    "point_trajectory_change_by_frame": "mean_i ||p_condition_i-p_original_i||/radius over active points, per frame",
    "so3_trajectory_change_by_frame": "geodesic angle between condition and original routed rotation, per frame",
    "peak_deformation_over_radius": "max_t RMS_i(||canonical_deformation_ti||)/radius",
    "deformation_envelope_correlation": "Pearson correlation of the two conditions' multi_bounce_envelope series",
    "projection_magnitude": "mean_t ||effective per-frame projection displacement||/radius",
}


def resolve_uid_with_fallback(record: dict, selection: dict) -> dict:
    uid = record["uid"]
    if common.glb_available(uid):
        return {"uid": uid, "replaced": False}
    cohort = record["cohort"]
    already_selected = {r["uid"] for r in selection["selected"]}
    for candidate in selection["eligible_uids"][cohort]:
        if candidate in already_selected or not common.glb_available(candidate):
            continue
        return {"uid": candidate, "replaced": True, "original_uid": uid,
                "reason": "original UID's GLB is unavailable; replacement drawn from the same "
                          "seeded eligible-UID order using GLB availability as the predeclared "
                          "criterion (appearance experiment only, per plan)"}
    return {"uid": uid, "replaced": False, "unavailable": True}


def canonical_points_and_mask(uid: str):
    with np.load(common.sample_path_for(uid, "floor")) as data:
        points = data["trajectory_positions_m"][CANONICAL_ROLLOUT_FOR_CORRESPONDENCE, 0]
        mask = data["point_active"][CANONICAL_ROLLOUT_FOR_CORRESPONDENCE, 0]
        stored_dino = data["dino_features"]
        stored_valid = data["dino_valid"]
    return points, mask, stored_dino, stored_valid


def source_to_rollout_matrix(uid: str):
    metadata = json.loads(common.metadata_path_for(uid, "floor").read_text())
    rollout = metadata["force"]["point_force_rollouts"][CANONICAL_ROLLOUT_FOR_CORRESPONDENCE]
    return rollout["source_to_rollout_matrix_4x4"]


def run_blender_condition(uid: str, condition: str, request_path: Path, out_dir: Path, *,
                           resolution: int, samples: int, elevation: float, device: str, background: str,
                           blender: Path, timeout: int = 1800) -> dict:
    cmd = [
        str(blender), "--background", "--factory-startup", "--python", str(BLENDER_SCRIPT), "--",
        "--object-path", str(common.glb_path_for_uid(uid)), "--output-dir", str(out_dir),
        "--request-json", str(request_path), "--material-condition", condition,
        "--resolution", str(resolution), "--samples", str(samples), "--quality", "95",
        "--elevation", str(elevation), "--device", device, "--background", background,
    ]
    return common.run_subprocess(cmd, timeout=timeout)


def detect_original_render_settings(uid: str) -> dict:
    """Auto-detect resolution from the dataset's stored image; samples/elevation/
    device/background are not separately recorded per-object, so this falls back
    to rendering/render_selected_pbr.py's own defaults (documented assumption)."""
    from PIL import Image
    image_path = None
    metadata = json.loads(common.metadata_path_for(uid, "floor").read_text())
    for relative in metadata.get("images", {}).values():
        candidate = common.metadata_path_for(uid, "floor").parent / relative
        if candidate.is_file():
            image_path = candidate
            break
    resolution = 2048
    if image_path is not None:
        with Image.open(image_path) as opened:
            resolution = max(opened.size)
    return {"resolution": resolution, "samples": 64, "elevation": 15.0, "device": "GPU", "background": "flat",
            "assumption": "samples/elevation/device/background match rendering/render_selected_pbr.py defaults; "
                           "resolution auto-detected from the stored front image"}


def dino_tensor_override(harness, dino_features: np.ndarray, dino_valid: np.ndarray):
    torch = harness.stack.torch
    device = harness.device
    dino = torch.from_numpy(dino_features.astype(np.float32))[None].to(device)
    valid = torch.from_numpy(dino_valid.astype(bool))[None].to(device)
    return dino, valid


def run_uid(harness, ledger, *, record: dict, uid: str, replaced: bool, blender: Path, overwrite: bool) -> dict:
    case_id = f"appearance/{record['family']}/{record['uid']}"
    if not overwrite and ledger.status(case_id) == "success":
        return {"case_id": case_id, "status": "skipped_already_done"}
    out_dir = common.OUTPUT_ROOT / EXPERIMENT / record["family"] / record["uid"]
    started = time.time()
    try:
        points, mask, stored_dino, stored_valid = canonical_points_and_mask(uid)
        matrix = source_to_rollout_matrix(uid)
        request_path = out_dir / "blender_request.json"
        common.atomic_write_json(request_path, {
            "points_physics": points.astype(float).tolist(), "point_mask": mask.astype(bool).tolist(),
            "source_to_rollout_matrix_4x4": [[float(v) for v in row] for row in matrix],
        })
        settings = detect_original_render_settings(uid)

        condition_reports = {}
        original_correspondence = None
        for condition in appearance_materials.CONDITION_ORDER:
            condition_dir = out_dir / "renders" / condition
            render_result = run_blender_condition(
                uid, condition, request_path, condition_dir,
                resolution=settings["resolution"], samples=settings["samples"],
                elevation=settings["elevation"], device=settings["device"], background=settings["background"],
                blender=blender,
            )
            if not render_result["ok"] or not (condition_dir / "correspondence.json").is_file():
                condition_reports[condition] = {"status": "render_failed", "render": {
                    k: v for k, v in render_result.items() if k != "command"}}
                continue
            correspondence = json.loads((condition_dir / "correspondence.json").read_text())
            if condition == "original":
                original_correspondence = correspondence
            elif original_correspondence is not None:
                same_pixels = np.allclose(
                    np.asarray(correspondence["pixels_xy"]), np.asarray(original_correspondence["pixels_xy"]), atol=1e-3,
                )
                same_visible = correspondence["visible"] == original_correspondence["visible"]
                if not (same_pixels and same_visible):
                    condition_reports.setdefault(condition, {})["correspondence_matches_original"] = False

            view_paths = [condition_dir / "views" / f"{name}.webp" for name in correspondence["view_names"]]
            regenerated = dino_regen.regenerate(
                view_paths, correspondence["pixels_xy"], correspondence["visible"],
            )
            report = {"status": "success", "dino": regenerated, "settings": settings}
            if condition == "original":
                report["reproduction_check"] = dino_regen.reproduction_check(
                    regenerated, stored_dino, stored_valid, threshold=REPRODUCTION_THRESHOLD,
                )
            condition_reports[condition] = report

        reproduction = condition_reports.get("original", {}).get("reproduction_check")
        reproduction_ok = bool(reproduction and reproduction["passed"])

        cases_by_condition = {}
        original_predictions = {}
        dt_by_key = {}
        for condition, report in condition_reports.items():
            if report.get("status") != "success":
                continue
            dino_override = dino_tensor_override(harness, report["dino"]["dino_features"], report["dino"]["dino_valid"])
            per_case = {}
            for environment in ("floor", "box"):
                for rollout in record["selected_rollouts"]:
                    batch = harness.batch(uid, rollout, environment)
                    batch["dino"], batch["dino_valid"] = dino_override
                    prediction = common.predict_rich(harness, batch)
                    key = f"{environment}/rollout_{rollout:02d}"
                    per_case[key] = prediction
                    dt_by_key[key] = float(batch["dt"][0].detach().cpu())
                    if condition == "original":
                        original_predictions[key] = prediction
            cases_by_condition[condition] = per_case

        comparison = {}
        for condition, per_case in cases_by_condition.items():
            if condition == "original":
                continue
            comparison[condition] = {}
            for key, prediction in per_case.items():
                base = original_predictions.get(key)
                if base is None:
                    continue
                mask_np = prediction.active_point_mask
                com_a = common.masked_com(prediction.trajectory[0], np.broadcast_to(mask_np, prediction.trajectory[0].shape[:2]))
                com_b = common.masked_com(base.trajectory[0], np.broadcast_to(mask_np, base.trajectory[0].shape[:2]))
                com_change = np.linalg.norm(com_a - com_b, axis=-1) / max(prediction.radius, 1e-8)
                point_change = (
                    np.linalg.norm(prediction.trajectory[0] - base.trajectory[0], axis=-1) * mask_np[None]
                ).sum(-1) / np.clip(mask_np.sum(), 1, None) / max(prediction.radius, 1e-8)
                so3_change = common.so3_geodesic_distance(prediction.rotation, base.rotation)
                deformation_norm = np.linalg.norm(prediction.canonical_deformation, axis=-1)
                peak_deformation = float(
                    np.sqrt((deformation_norm ** 2 * mask_np[None]).sum(-1) / np.clip(mask_np.sum(), 1, None)).max()
                    / max(prediction.radius, 1e-8)
                )
                envelope_corr = common.pearson_correlation(prediction.envelope, base.envelope)
                dino_a = condition_reports[condition]["dino"]["dino_features"]
                dino_b = condition_reports["original"]["dino"]["dino_features"]
                dino_dist = common.mean_pointwise_cosine_distance(
                    dino_a.astype(np.float32), dino_b.astype(np.float32), mask_np,
                )
                comparison[condition][key] = {
                    "route_transition": f"{base.route_name}->{prediction.route_name}",
                    "retrieved_uid_jaccard_vs_original": common.jaccard_overlap(
                        prediction.retrieved_uids, base.retrieved_uids,
                    ),
                    "mean_pointwise_dino_cosine_distance_vs_original": dino_dist,
                    "com_trajectory_change_by_frame": com_change.tolist(),
                    "point_trajectory_change_by_frame": point_change.tolist(),
                    "so3_trajectory_change_by_frame": so3_change.tolist(),
                    "peak_deformation_over_radius": peak_deformation,
                    "deformation_envelope_correlation": envelope_corr,
                    "projection_magnitude": float(
                        np.linalg.norm(prediction.projection_displacement, axis=-1).mean() / max(prediction.radius, 1e-8)
                    ),
                }

        for condition, per_case in cases_by_condition.items():
            for key, prediction in per_case.items():
                npz_path = out_dir / "predictions" / condition / f"{key.replace('/', '_')}.npz"
                common.atomic_savez(npz_path, **prediction.to_npz_arrays(dt=dt_by_key[key]))

        representative_key = "floor/rollout_00"
        sheet_rows = []
        metadata_path = common.metadata_path_for(uid, "floor")
        for condition in appearance_materials.CONDITION_ORDER:
            report = condition_reports.get(condition, {})
            prediction = cases_by_condition.get(condition, {}).get(representative_key)
            appearance_image = out_dir / "renders" / condition / "views" / "front.webp"
            trajectory_image = None
            if prediction is not None and (appearance_image.is_file()):
                npz_path = out_dir / "predictions" / condition / f"{representative_key.replace('/', '_')}.npz"
                render_dir = out_dir / "representative_render" / condition
                render_record = common.render_case(
                    npz_path, metadata_path, render_dir, mesh_path=None, mode="points",
                    resolution=384, source_rollout_index=0,
                )
                if render_record.get("ok"):
                    frame_path = Path(render_record["frames_dir"]) / "frame_0030.png"
                    if frame_path.is_file():
                        trajectory_image = frame_path
            text_lines = [f"condition={condition}", f"status={report.get('status')}"]
            if prediction is not None:
                text_lines += [
                    f"route={prediction.route_name} p_soft={prediction.p_soft:.3f}",
                    f"retrieved={prediction.retrieved_uids}",
                ]
            if condition == "original" and reproduction is not None:
                text_lines.append(
                    f"repro cos_dist={reproduction['mean_pointwise_cosine_distance']:.4f} "
                    f"passed={reproduction['passed']}"
                )
            sheet_rows.append({
                "label": condition, "appearance_image": appearance_image if appearance_image.is_file() else None,
                "trajectory_image": trajectory_image, "text_lines": text_lines,
            })
        common.build_appearance_comparison_sheet(sheet_rows, out_dir / "appearance_comparison_sheet.png")

        provenance = common.provenance_header(device=harness.device, extra={
            "case_id": case_id, "experiment": EXPERIMENT,
            "uid": uid, "family": record["family"], "requested_uid": record["uid"], "replaced": replaced,
            "reproduction_check": reproduction, "reproduction_check_passed": reproduction_ok,
            "condition_dino_summaries": {
                condition: {
                    "status": report.get("status"),
                    "model": report.get("dino", {}).get("model"),
                    "valid_point_count": int(report["dino"]["dino_valid"].sum()) if "dino" in report else None,
                }
                for condition, report in condition_reports.items()
            },
            "comparison_vs_original": comparison,
            "metric_definitions": APPEARANCE_METRIC_DEFINITIONS,
            "elapsed_seconds": round(time.time() - started, 3),
            "status": "success" if reproduction_ok else "reproduction_check_failed",
        })
        common.atomic_write_json(out_dir / "provenance.json", provenance)
        ledger.record(case_id, provenance["status"], elapsed_seconds=provenance["elapsed_seconds"])
        return {"case_id": case_id, "status": provenance["status"]}
    except Exception as error:
        failure = {"case_id": case_id, "status": "failed", "error": repr(error), "traceback": traceback.format_exc()}
        common.atomic_write_json(out_dir / "failure.json", failure)
        ledger.record(case_id, "failed", error=repr(error))
        return failure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--blender", type=Path, default=common.BLENDER_EXECUTABLE)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-uids", type=int)
    args = parser.parse_args()

    appearance_materials.validate()
    selection = common.load_selection()
    try:
        harness = common.Harness.load(device=args.device)
    except Exception as error:
        print(f"[warn] falling back to cpu: {error!r}", file=sys.stderr)
        harness = common.Harness.load(device="cpu")
    ledger = common.CaseLedger(common.OUTPUT_ROOT / EXPERIMENT / "ledger.jsonl")

    records = selection["selected"]
    if args.limit_uids:
        records = records[: args.limit_uids]

    results = []
    for index, record in enumerate(records, 1):
        resolved = resolve_uid_with_fallback(record, selection)
        if resolved.get("unavailable"):
            print(f"[{index}/{len(records)}] {record['uid']}: GLB unavailable, no replacement found; recording unavailable")
            common.atomic_write_json(
                common.OUTPUT_ROOT / EXPERIMENT / record["family"] / record["uid"] / "unavailable.json",
                {"uid": record["uid"], "reason": "no GLB asset available for this or any fallback UID"},
            )
            results.append({"case_id": record["uid"], "status": "unavailable"})
            continue
        print(f"[{index}/{len(records)}] {record['uid']} -> uid used: {resolved['uid']} (replaced={resolved.get('replaced', False)})")
        result = run_uid(
            harness, ledger, record=record, uid=resolved["uid"], replaced=resolved.get("replaced", False),
            blender=args.blender, overwrite=args.overwrite,
        )
        results.append(result)
        print(f"  -> {result['status']}", flush=True)

    summary = {
        "total": len(results),
        "success": sum(1 for r in results if r["status"] == "success"),
        "reproduction_check_failed": sum(1 for r in results if r["status"] == "reproduction_check_failed"),
        "unavailable": sum(1 for r in results if r["status"] == "unavailable"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
    }
    common.atomic_write_json(common.OUTPUT_ROOT / EXPERIMENT / "run_summary.json", summary)
    print(f"Done: {summary}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
