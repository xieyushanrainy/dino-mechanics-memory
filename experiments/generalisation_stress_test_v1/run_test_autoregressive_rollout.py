#!/usr/bin/env python3
"""Experiment C: autoregressive rollout.

Feeds generated point clouds back as the next two-frame observation in
5-frame chunks (11 chunks of 5 + a final chunk truncated to 4, covering the
59-frame future horizon: 2 + 59 = 61 total frames). Compares ground truth,
standard one-shot inference, a teacher-forced 5-frame-chunk control, and two
explicitly labelled autoregressive variants (fixed-reference and re-anchored).
Must be run in the mpm-dino-poc conda environment.

Reference/graph/rest-edge contract (see MODEL_INPUT_KEYS in
trajectory_dataset.py and RealisticImpulseDataset.__getitem__ in
realistic_dataset.py, investigated before writing this script):
  * "reference" is literally the object's frame-0 observed positions.
  * neighbour_indices/neighbour_mask/rest_edge_vectors/rest_edge_lengths are
    a fixed mutual-kNN graph (candidate_k=12, max_neighbours=8) built once
    from that same frame-0 reference + input_mask.
  * The model has no notion of global time: it only ever consumes (x0, x1,
    reference, graph, ...) and predicts the next 59 frames. Autoregression
    is therefore purely a matter of what (x0, x1, reference, graph) each
    chunk is fed.

Variants:
  * fixed_reference: reference/graph/rest-edge stay pinned to the original
    frame-0 values for every chunk; only x0,x1 change.
  * re_anchored: reference is reset to each chunk's new x0 and the graph is
    rebuilt from it with the same parameters the dataset originally used.
  * teacher_forced: a control that restarts every 5-frame prediction from the
    ACTUAL ground-truth two frames at that global offset (never from the
    model's own predictions), isolating repeated-call behaviour from
    accumulated prediction error. Uses the original fixed reference/graph,
    like the standard one-shot call, so only the restart source varies.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

EXPERIMENT = "autoregressive_rollout"
CHUNK_SIZE = 5
METHODS = ("ground_truth", "one_shot", "teacher_forced", "fixed_reference", "re_anchored")
SUMMARY_BANDS = {"frames_2_10": (2, 11), "frames_11_30": (11, 31), "frames_31_60": (31, 61)}

AR_METRIC_DEFINITIONS = {
    "radius_normalised_point_error": "per frame, vs ground truth; see common.METRIC_DEFINITIONS",
    "com_error": "||masked_com(method) - masked_com(ground_truth)|| / radius, per frame",
    "so3_geodesic_rotation_error": (
        "geodesic angle between this method's per-frame Kabsch rotation "
        "(fit to the ORIGINAL canonical reference_shape, not the model's "
        "internal per-chunk-relative rotation) and the standard one-shot "
        "method's Kabsch rotation, at the same global frame"
    ),
    "deformation_magnitude": "RMS_i(||p_i-(com+R@ref_i)||)/radius using the same Kabsch fit, per frame",
    "minimum_boundary_distance": "min inward signed distance to the original (unmodified) active planes, per frame",
    "projection_magnitude": "||per-frame non-penetration shift||/radius, per frame (undefined for ground_truth)",
    "inter_frame_velocity": "||com[t]-com[t-1]||, per frame",
    "discontinuity_at_restart": "|inter_frame_velocity[r]-inter_frame_velocity[r-1]| at each chunk-restart frame r",
}


def chunk_takes() -> list:
    remaining = common.FUTURE_FRAMES
    takes = []
    while remaining > 0:
        take = min(CHUNK_SIZE, remaining)
        takes.append(take)
        remaining -= take
    return takes


def restart_frame_indices() -> list:
    indices, cursor = [], 2
    for take in chunk_takes():
        indices.append(cursor)
        cursor += take
    return indices


def run_chunked_rollout(harness, base_batch: dict, gt_positions: np.ndarray, variant: str) -> dict:
    torch = harness.stack.torch
    from dino_mechanics_memory.graph_ops import build_mutual_knn_graph

    device = base_batch["x0"].device
    takes = chunk_takes()
    accumulated = [
        base_batch["x0"][0].detach().cpu().numpy(),
        base_batch["x1"][0].detach().cpu().numpy(),
    ]
    projection_accumulated = []
    per_chunk = []
    current_x0, current_x1 = base_batch["x0"], base_batch["x1"]

    for chunk_index, take in enumerate(takes):
        if variant == "teacher_forced":
            start = CHUNK_SIZE * chunk_index
            current_x0 = torch.from_numpy(gt_positions[start]).to(device=device, dtype=base_batch["x0"].dtype)[None]
            current_x1 = torch.from_numpy(gt_positions[start + 1]).to(device=device, dtype=base_batch["x0"].dtype)[None]

        modified = common.clone_batch(base_batch)
        modified["x0"] = current_x0
        modified["x1"] = current_x1
        if variant == "re_anchored" and chunk_index > 0:
            try:
                graph = build_mutual_knn_graph(
                    current_x0[0], base_batch["input_mask"][0], candidate_k=12, max_neighbours=8,
                )
            except Exception as error:
                return {"ok": False, "error": f"chunk {chunk_index}: graph rebuild failed: {error!r}",
                        "per_chunk": per_chunk}
            modified["reference"] = current_x0.clone()
            for key, value in graph.items():
                modified[key] = value.to(device)[None]

        try:
            prediction = common.predict_rich(harness, modified)
        except Exception as error:
            return {"ok": False, "error": f"chunk {chunk_index}: predict failed: {error!r}",
                    "per_chunk": per_chunk}

        future = prediction.trajectory[0, 2:2 + take]
        accumulated.extend(list(future))
        projection = prediction.post_projection_future[:take] - prediction.pre_projection_future[:take]
        projection_accumulated.extend(list(projection))
        per_chunk.append({
            "chunk_index": chunk_index, "take": take,
            "p_soft": prediction.p_soft, "route": prediction.route, "route_name": prediction.route_name,
            "retrieved_uids": prediction.retrieved_uids,
            "mean_projection_fraction": prediction.mean_projection_fraction,
            "minimum_signed_distance": prediction.minimum_signed_distance,
        })
        last_two = prediction.trajectory[0, 2 + take - 2:2 + take]
        current_x0 = torch.from_numpy(last_two[0]).to(device=device, dtype=base_batch["x0"].dtype)[None]
        current_x1 = torch.from_numpy(last_two[1]).to(device=device, dtype=base_batch["x0"].dtype)[None]

    positions = np.stack(accumulated, axis=0)
    if positions.shape[0] != common.TOTAL_FRAMES:
        return {"ok": False, "error": f"expected {common.TOTAL_FRAMES} frames, got {positions.shape[0]}",
                "per_chunk": per_chunk}
    projection_series = np.zeros_like(positions[2:])
    stacked_projection = np.stack(projection_accumulated, axis=0)
    projection_series[: len(stacked_projection)] = stacked_projection
    routes = {chunk["route_name"] for chunk in per_chunk}
    return {
        "ok": True, "positions": positions, "projection_future": projection_series,
        "per_chunk": per_chunk, "route_changed_across_chunks": len(routes) > 1,
    }


def compute_method_metrics(*, positions: np.ndarray, mask: np.ndarray, reference_shape: np.ndarray,
                            radius: float, gt_positions: np.ndarray, gt_com: np.ndarray,
                            one_shot_rotation: np.ndarray, boundary_point: np.ndarray,
                            boundary_normal: np.ndarray, boundary_mask: np.ndarray,
                            projection_future: "np.ndarray | None") -> dict:
    mask_bt = np.broadcast_to(mask, positions.shape[:2])
    com = common.masked_com(positions, mask_bt)
    _, rotation = common.kabsch_rotation_series(reference_shape, mask, positions)
    canonical = com[:, None, :] + np.einsum("tij,nj->tni", rotation, reference_shape)
    deviation = np.linalg.norm(positions - canonical, axis=-1)
    weight = mask_bt.astype(np.float64)
    deformation_magnitude = np.sqrt(
        (deviation ** 2 * weight).sum(-1) / np.clip(weight.sum(-1), 1e-8, None)
    ) / max(radius, 1e-8)

    point_error = common.radius_normalised_point_error(positions, gt_positions, mask_bt, radius)
    com_error = np.linalg.norm(com - gt_com, axis=-1) / max(radius, 1e-8)
    rotation_error = common.so3_geodesic_distance(rotation, one_shot_rotation)
    boundary_distance = common.min_boundary_distance(positions, mask, boundary_point, boundary_normal, boundary_mask)
    velocity = common.inter_frame_velocity(positions, mask_bt)

    if projection_future is not None:
        projection_magnitude = np.zeros(positions.shape[0])
        projection_magnitude[2:] = np.linalg.norm(projection_future, axis=-1) / max(radius, 1e-8)
    else:
        projection_magnitude = np.full(positions.shape[0], np.nan)

    discontinuity = {}
    for restart in restart_frame_indices()[1:]:
        if 1 <= restart < len(velocity):
            discontinuity[str(restart)] = float(abs(velocity[restart] - velocity[restart - 1]))

    def band(values: np.ndarray) -> dict:
        return {
            name: float(np.nanmean(values[start:end]))
            for name, (start, end) in SUMMARY_BANDS.items()
        }

    return {
        "radius_normalised_point_error": point_error.tolist(),
        "com_error": com_error.tolist(),
        "so3_geodesic_rotation_error": rotation_error.tolist(),
        "deformation_magnitude": deformation_magnitude.tolist(),
        "minimum_boundary_distance": boundary_distance.tolist(),
        "projection_magnitude": projection_magnitude.tolist(),
        "inter_frame_velocity": velocity.tolist(),
        "discontinuity_at_restart": discontinuity,
        "final_frame_point_error": float(point_error[-1]),
        "summary_bands": {
            "radius_normalised_point_error": band(point_error),
            "com_error": band(com_error),
            "so3_geodesic_rotation_error": band(rotation_error),
            "deformation_magnitude": band(deformation_magnitude),
        },
    }


def run_case(harness, ledger, *, uid: str, family: str, environment: str, rollout: int, overwrite: bool) -> dict:
    case_id = f"{family}/{uid}/{environment}/rollout_{rollout:02d}"
    if not overwrite and ledger.status(case_id) == "success":
        return {"case_id": case_id, "status": "skipped_already_done"}
    out_dir = common.case_dir(EXPERIMENT, family, uid, environment, rollout, "")
    started = time.time()
    try:
        base_batch = harness.batch(uid, rollout, environment)
        gt_positions, gt_active = common.ground_truth_trajectory(base_batch)
        mask = base_batch["input_mask"][0].detach().cpu().numpy().astype(bool)

        one_shot = common.predict_rich(harness, base_batch)
        radius = one_shot.radius
        reference_shape = one_shot.reference_shape
        gt_com = common.masked_com(gt_positions, np.broadcast_to(mask, gt_positions.shape[:2]))
        _, one_shot_rotation = common.kabsch_rotation_series(reference_shape, mask, one_shot.trajectory[0])

        boundary_point = base_batch["boundary_point"][0].detach().cpu().numpy()
        boundary_normal = base_batch["boundary_normal"][0].detach().cpu().numpy()
        boundary_mask = base_batch["boundary_mask"][0].detach().cpu().numpy().astype(bool)

        methods_out = {}

        # The non-penetration projection is a per-frame GLOBAL shift, identical
        # for every active point, so any single active point's delta gives the
        # true per-frame projection vector.
        active_index = int(np.flatnonzero(mask)[0])
        one_shot_projection = (
            one_shot.post_projection_future[:, active_index] - one_shot.pre_projection_future[:, active_index]
        )

        methods_out["ground_truth"] = {
            "positions": gt_positions, "projection_future": None, "extra": {},
        }
        methods_out["one_shot"] = {
            "positions": one_shot.trajectory[0], "projection_future": one_shot_projection,
            "extra": one_shot.to_provenance(),
        }

        for variant, key in (("teacher_forced", "teacher_forced"), ("fixed_reference", "fixed_reference"),
                             ("re_anchored", "re_anchored")):
            rollout_result = run_chunked_rollout(harness, base_batch, gt_positions, variant)
            if not rollout_result["ok"]:
                methods_out[key] = {"error": rollout_result["error"], "per_chunk": rollout_result.get("per_chunk", [])}
                continue
            methods_out[key] = {
                "positions": rollout_result["positions"],
                "projection_future": rollout_result["projection_future"][:, active_index],
                "extra": {
                    "per_chunk": rollout_result["per_chunk"],
                    "route_changed_across_chunks": rollout_result["route_changed_across_chunks"],
                },
            }

        metrics_by_method = {}
        for method, payload in methods_out.items():
            if "positions" not in payload:
                continue
            npz_path = out_dir / f"{method}_trajectory.npz"
            common.save_renderer_npz(npz_path, payload["positions"], np.broadcast_to(mask, payload["positions"].shape[:2]), float(base_batch["dt"][0]))
            metrics = compute_method_metrics(
                positions=payload["positions"], mask=mask, reference_shape=reference_shape, radius=radius,
                gt_positions=gt_positions, gt_com=gt_com, one_shot_rotation=one_shot_rotation,
                boundary_point=boundary_point, boundary_normal=boundary_normal, boundary_mask=boundary_mask,
                projection_future=payload["projection_future"],
            )
            metrics_by_method[method] = {**metrics, **payload["extra"]}
        for method, payload in methods_out.items():
            if "positions" not in payload:
                metrics_by_method[method] = {"error": payload["error"], "per_chunk": payload.get("per_chunk", [])}

        provenance = common.provenance_header(device=harness.device, extra={
            "case_id": case_id, "experiment": EXPERIMENT,
            "uid": uid, "family": family, "environment": environment, "rollout": rollout,
            "chunk_takes": chunk_takes(), "restart_frame_indices": restart_frame_indices(),
            "route_one_shot": one_shot.route_name, "p_soft_one_shot": one_shot.p_soft,
            "metrics_by_method": metrics_by_method,
            "metric_definitions": AR_METRIC_DEFINITIONS,
            "elapsed_seconds": round(time.time() - started, 3),
            "status": "success",
        })
        common.atomic_write_json(out_dir / "provenance.json", provenance)
        ledger.record(case_id, "success", elapsed_seconds=provenance["elapsed_seconds"])
        return {"case_id": case_id, "status": "success"}
    except Exception as error:
        failure = {"case_id": case_id, "status": "failed", "error": repr(error), "traceback": traceback.format_exc()}
        common.atomic_write_json(out_dir / "failure.json", failure)
        ledger.record(case_id, "failed", error=repr(error))
        return failure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    selection = common.load_selection()
    try:
        harness = common.Harness.load(device=args.device)
    except Exception as error:
        print(f"[warn] falling back to cpu: {error!r}", file=sys.stderr)
        harness = common.Harness.load(device="cpu")
    ledger = common.CaseLedger(common.OUTPUT_ROOT / EXPERIMENT / "ledger.jsonl")

    cases = []
    for record in selection["selected"]:
        for environment in ("floor", "box"):
            for rollout in record["selected_rollouts"]:
                cases.append((record["uid"], record["family"], environment, rollout))
    if args.limit:
        cases = cases[: args.limit]

    results = []
    for index, (uid, family, environment, rollout) in enumerate(cases, 1):
        print(f"[{index}/{len(cases)}] {family} {uid} {environment} rollout {rollout}", flush=True)
        result = run_case(harness, ledger, uid=uid, family=family, environment=environment, rollout=rollout, overwrite=args.overwrite)
        results.append(result)
        print(f"  -> {result['status']}", flush=True)

    summary = {
        "total": len(results),
        "success": sum(1 for r in results if r["status"] == "success"),
        "skipped_already_done": sum(1 for r in results if r["status"] == "skipped_already_done"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
    }
    common.atomic_write_json(common.OUTPUT_ROOT / EXPERIMENT / "run_summary.json", summary)
    print(f"Done: {summary}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
