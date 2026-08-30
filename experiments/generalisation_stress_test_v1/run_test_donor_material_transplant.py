#!/usr/bin/env python3
"""Bidirectional paired donor-material intervention for PhysTrace V4.

For each declared rigid/soft pair, render both target geometries twice: with
their original material and with the paired object's actual GLB materials.
Geometry, physics inputs, cameras, points, and point/pixel correspondence stay
target-specific and fixed.  Fresh DINO features drive the frozen gate,
retrieval, and selected V4 inference path.

All generated artifacts deliberately remain below this experiment directory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import dino_regen  # noqa: E402
from run_test_appearance_intervention import (  # noqa: E402
    canonical_points_and_mask,
    dino_tensor_override,
    source_to_rollout_matrix,
)

EXPERIMENT = "donor_material_transplant"
OUTPUT_ROOT = HERE / "outputs" / EXPERIMENT
BLENDER_SCRIPT = HERE / "blender_appearance_pbr_and_projection.py"
REPRODUCTION_THRESHOLD = 0.10
PAIRS = (
    ("a6136acac74a4288a110ee36219ec00d", "9403a721317a46a8ba05f76c9ffb86c6"),
    ("8c60faca6152405e9d35784efa8b9aa1", "e311e426540d43f0805638bcad1763f3"),
    ("4f19436380134ceeb370bb0eb0b7a41d", "b1e50932b5bc496daa1f52837c844556"),
    # Additional pairs requested after the initial run.  Frozen without
    # inspecting predictions: lexicographically first three unused rigid UIDs
    # paired with the lexicographically first three unused soft UIDs from the
    # same sealed-test eligibility lists.
    ("01703db211c44aca8c378dd2f8296f94", "5072de467d74471fbbc7d945514c5d27"),
    ("2517de834ad7418ea367ecdacd13524c", "761f243d79484529945f80a5c14274bd"),
    ("3ab23db82b9b42e7af8fc1818c01b885", "85979776d460417ea0db90a10a38122b"),
    # Next four unused UIDs from those same frozen lexicographic lists.
    ("4534e0b8ff93409bb98443b2dca652a9", "940e2e9cd5004427954c74c0cfbb394d"),
    ("6b00b5930b0f4516964d527ef0731386", "bb7f1005b8064564804ebec08df4fea9"),
    ("8a417cb6d9244451921e973fa469b43f", "c39a2b004e7c411fb5e8cd6e48b75327"),
    ("92713f04988a4bada3b72b7db87fe058", "c4723331d1a2400d942c00004d59e1cc"),
)
FAMILY = {uid: family for rigid, soft in PAIRS for uid, family in ((rigid, "rigid"), (soft, "soft"))}
DONOR = {uid: donor for rigid, soft in PAIRS for uid, donor in ((rigid, soft), (soft, rigid))}
ROLLOUTS = (1, 6)
ENVIRONMENTS = ("floor", "box")


def render_settings() -> dict:
    """Frozen defaults used by the source PBR renderer.

    This avoids making the experiment runner depend on Pillow merely to read
    dimensions; the selected dataset renders and the completed Experiment A
    provenance use 2048-square views with these same documented defaults.
    """
    return {"resolution": 2048, "samples": 64, "elevation": 15.0,
            "device": "GPU", "background": "flat"}


def render(uid: str, donor_uid: str | None, request: Path, destination: Path, settings: dict,
           blender: Path) -> dict:
    condition = "original" if donor_uid is None else "donor_material"
    command = [
        str(blender), "--background", "--factory-startup", "--python", str(BLENDER_SCRIPT), "--",
        "--object-path", str(common.glb_path_for_uid(uid)),
        "--output-dir", str(destination), "--request-json", str(request),
        "--material-condition", condition,
        "--resolution", str(settings["resolution"]), "--samples", str(settings["samples"]),
        "--quality", "95", "--elevation", str(settings["elevation"]),
        "--device", settings["device"], "--background", settings["background"],
    ]
    if donor_uid is not None:
        command += ["--donor-object-path", str(common.glb_path_for_uid(donor_uid))]
    return common.run_subprocess(command, timeout=1800)


def prediction_change(base, changed) -> dict:
    mask = changed.active_point_mask
    point_delta = np.linalg.norm(changed.trajectory[0] - base.trajectory[0], axis=-1)
    mean_by_frame = (point_delta * mask[None]).sum(-1) / max(int(mask.sum()), 1) / max(changed.radius, 1e-8)
    return {
        "p_soft_delta": changed.p_soft - base.p_soft,
        "route_transition": f"{base.route_name}->{changed.route_name}",
        "retrieved_uid_jaccard": common.jaccard_overlap(changed.retrieved_uids, base.retrieved_uids),
        "mean_point_trajectory_change_over_radius": float(mean_by_frame.mean()),
        "max_point_trajectory_change_over_radius": float(mean_by_frame.max()),
    }


def run_target(harness, uid: str, blender: Path, overwrite: bool) -> dict:
    donor_uid = DONOR[uid]
    target_dir = OUTPUT_ROOT / FAMILY[uid] / uid
    provenance_path = target_dir / "provenance.json"
    if provenance_path.is_file() and not overwrite:
        existing = json.loads(provenance_path.read_text())
        if existing.get("status") in ("success", "reproduction_check_failed"):
            return existing
    started = time.time()
    try:
        for required_uid in (uid, donor_uid):
            if not common.glb_available(required_uid):
                raise FileNotFoundError(f"missing GLB for {required_uid}: {common.glb_path_for_uid(required_uid)}")
        points, mask, stored_dino, stored_valid = canonical_points_and_mask(uid)
        request = target_dir / "blender_request.json"
        common.atomic_write_json(request, {
            "points_physics": points.astype(float).tolist(),
            "point_mask": mask.astype(bool).tolist(),
            "source_to_rollout_matrix_4x4": np.asarray(source_to_rollout_matrix(uid), dtype=float).tolist(),
        })
        settings = render_settings()
        condition_data = {}
        for condition, material_donor in (("original", None), ("donor_material", donor_uid)):
            condition_dir = target_dir / "renders" / condition
            render_result = render(uid, material_donor, request, condition_dir, settings, blender)
            if not render_result["ok"] or not (condition_dir / "correspondence.json").is_file():
                raise RuntimeError(f"Blender failed for {uid}/{condition}: {render_result.get('stderr', '')[-2000:]}")
            correspondence = json.loads((condition_dir / "correspondence.json").read_text())
            views = [condition_dir / "views" / f"{name}.webp" for name in correspondence["view_names"]]
            regenerated = dino_regen.regenerate(views, np.asarray(correspondence["pixels_xy"]),
                                                 np.asarray(correspondence["visible"]))
            common.atomic_savez(
                target_dir / "dino" / f"{condition}.npz",
                dino_features=regenerated["dino_features"], dino_valid=regenerated["dino_valid"],
                counts=regenerated["counts"],
            )
            condition_data[condition] = {"correspondence": correspondence, "dino": regenerated}

        original_corr = condition_data["original"]["correspondence"]
        donor_corr = condition_data["donor_material"]["correspondence"]
        correspondence_fixed = bool(
            np.allclose(original_corr["pixels_xy"], donor_corr["pixels_xy"], atol=1e-3)
            and original_corr["visible"] == donor_corr["visible"]
        )
        reproduction = dino_regen.reproduction_check(
            condition_data["original"]["dino"], stored_dino, stored_valid, REPRODUCTION_THRESHOLD,
        )
        predictions = {condition: {} for condition in condition_data}
        for condition, report in condition_data.items():
            dino, valid = dino_tensor_override(
                harness, report["dino"]["dino_features"], report["dino"]["dino_valid"])
            for environment in ENVIRONMENTS:
                for rollout in ROLLOUTS:
                    batch = harness.batch(uid, rollout, environment)
                    batch["dino"], batch["dino_valid"] = dino, valid
                    prediction = common.predict_rich(harness, batch)
                    key = f"{environment}/rollout_{rollout:02d}"
                    predictions[condition][key] = prediction
                    common.atomic_savez(
                        target_dir / "predictions" / condition / f"{environment}_rollout_{rollout:02d}.npz",
                        **prediction.to_npz_arrays(dt=float(batch["dt"][0].detach().cpu())),
                    )
        dino_distance = common.mean_pointwise_cosine_distance(
            condition_data["donor_material"]["dino"]["dino_features"].astype(np.float32),
            condition_data["original"]["dino"]["dino_features"].astype(np.float32), mask,
        )
        cases = {}
        for key, original in predictions["original"].items():
            donor_prediction = predictions["donor_material"][key]
            cases[key] = {
                "original": original.to_provenance(),
                "donor_material": donor_prediction.to_provenance(),
                "change": prediction_change(original, donor_prediction),
            }
        status = "success" if reproduction["passed"] else "reproduction_check_failed"
        provenance = common.provenance_header(device=harness.device, extra={
            "case_id": f"{EXPERIMENT}/{FAMILY[uid]}/{uid}", "experiment": EXPERIMENT,
            "status": status, "uid": uid, "family": FAMILY[uid],
            "donor_uid": donor_uid, "donor_family": FAMILY[donor_uid],
            "pair_direction": f"{FAMILY[donor_uid]}_material_to_{FAMILY[uid]}_geometry",
            "rollouts": list(ROLLOUTS), "environments": list(ENVIRONMENTS),
            "reproduction_check": reproduction, "correspondence_fixed": correspondence_fixed,
            "mean_pointwise_dino_cosine_distance": dino_distance,
            "material_transfer_contract": "donor GLB material node graphs and image references; generated-coordinate box projection; donor geometry removed",
            "cases": cases, "elapsed_seconds": time.time() - started,
        })
        common.atomic_write_json(provenance_path, provenance)
        return provenance
    except Exception as error:
        failure = {
            "status": "failed", "uid": uid, "donor_uid": donor_uid,
            "error": repr(error), "traceback": traceback.format_exc(), "elapsed_seconds": time.time() - started,
        }
        common.atomic_write_json(target_dir / "failure.json", failure)
        return failure


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--blender", type=Path, default=Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-targets", type=int)
    args = parser.parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    harness = common.Harness.load(device=args.device)
    targets = [uid for pair in PAIRS for uid in pair]
    if args.limit_targets:
        targets = targets[:args.limit_targets]
    results = []
    for index, uid in enumerate(targets, 1):
        print(f"[{index}/{len(targets)}] {FAMILY[uid]} target {uid} <- {FAMILY[DONOR[uid]]} donor {DONOR[uid]}", flush=True)
        result = run_target(harness, uid, args.blender, args.overwrite)
        results.append(result)
        print(f"  {result['status']}", flush=True)
        if result["status"] != "failed":
            representative = result["cases"]["floor/rollout_01"]
            print(
                f"  p_soft {representative['original']['p_soft']:.6f} -> "
                f"{representative['donor_material']['p_soft']:.6f}; "
                f"route {representative['change']['route_transition']}", flush=True,
            )
    summary = {
        "total": len(results),
        "success": sum(r["status"] == "success" for r in results),
        "reproduction_check_failed": sum(r["status"] == "reproduction_check_failed" for r in results),
        "failed": sum(r["status"] == "failed" for r in results),
    }
    common.atomic_write_json(OUTPUT_ROOT / "run_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
