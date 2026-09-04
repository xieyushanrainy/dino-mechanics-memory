#!/usr/bin/env python3
"""Render before/after predicted paths for the appearance-transfer successes.

The donor-material experiment leaves predicted trajectories but no motion video.
This renders the pair that matters for each target: the path predicted from the
object's own appearance, and the path predicted after a donor's material is
applied to the identical geometry and motion.

Both are rendered through one camera computed over the union of the pair, so the
difference on screen is the change in predicted path rather than a change of
framing. The "after" clip carries the donor's materials baked onto the target's
own geometry, so it shows the appearance DINO was actually given; produce that
asset first with ``export_donor_material_glb.py``.

  conda run -n mpm-dino-poc python \\
    experiments/generalisation_stress_test_v1/render_appearance_gallery.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common


OUTPUT_ROOT = common.EXPERIMENT_ROOT / "outputs" / "donor_material_transplant"
VARIANTS = ("original", "donor_material")
# The two reproduction-passed targets whose donor appearance changed the
# deployed material route, as reported in CURRENT_STRESS_TEST_ARTIFACTS.md.
DEFAULT_TARGETS = (
    ("rigid", "3ab23db82b9b42e7af8fc1818c01b885", "floor", 1),
    ("soft", "bb7f1005b8064564804ebec08df4fea9", "floor", 1),
)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    value.add_argument("--mode", default="mesh", choices=("mesh", "overlay", "points"))
    value.add_argument("--resolution", type=int, default=512)
    value.add_argument("--all-cases", action="store_true",
                       help="Render every environment/rollout, not just the thesis case")
    value.add_argument("--overwrite", action="store_true")
    value.add_argument("--dry-run", action="store_true")
    return value


def shared_camera(paths: list[Path]) -> tuple[list[float], float]:
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for path in paths:
        with np.load(path, allow_pickle=False) as loaded:
            points = loaded["point_positions"].reshape(-1, 3)
        lower = np.minimum(lower, points.min(0))
        upper = np.maximum(upper, points.max(0))
    return [float(v) for v in 0.5 * (lower + upper)], max(float(np.max(upper - lower)), 0.25)


def main() -> int:
    args = parser().parse_args()
    root = args.output_root.resolve()
    report = []

    for family, uid, environment, rollout in DEFAULT_TARGETS:
        target = root / family / uid
        provenance = json.loads((target / "provenance.json").read_text())
        keys = list(provenance["cases"]) if args.all_cases else [f"{environment}/rollout_{rollout:02d}"]
        for key in keys:
            report.extend(render_one(args, root, target, provenance, key, family, uid))
        continue

    summary = {
        "experiment": "donor_material_transplant", "mode": args.mode,
        "rendered": sum(1 for e in report for v in e.get("variants", {}).values() if v.get("status") == "rendered"),
        "skipped": sum(1 for e in report for v in e.get("variants", {}).values() if v.get("status") == "skipped"),
        "failed": sum(1 for e in report for v in e.get("variants", {}).values() if v.get("status") == "failed"),
        "shared_camera_per_case": True, "targets": report,
    }
    if not args.dry_run:
        common.atomic_write_json(root / "gallery_render_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("rendered", "skipped", "failed")}, indent=2))
    return 1 if summary["failed"] else 0


def render_one(args, root, target, provenance, key, family, uid):
    """Render the before/after pair for one environment and rollout."""
    environment, rollout_name = key.split("/")
    rollout = int(rollout_name.split("_")[1])
    case = provenance["cases"][key]
    trajectories = {
        variant: target / "predictions" / variant / f"{environment}_rollout_{rollout:02d}.npz"
        for variant in VARIANTS
    }
    missing = [str(p) for p in trajectories.values() if not p.is_file()]
    if missing:
        return [{"uid": uid, "case": key, "error": "missing prediction", "paths": missing}]
    camera_target, camera_scale = shared_camera(list(trajectories.values()))
    metadata_path = common.metadata_path_for(uid, environment)
    # The donor variant transplants the donor's materials inside Blender at
    # render time, exactly as the appearance experiment does. Baking to a GLB
    # cannot work: glTF has no generated-coordinate box projection, so the
    # exporter rebinds the donor texture to the target's own UVs and the
    # appearance that DINO was shown is lost.
    donor_glb = common.glb_path_for_uid(provenance["donor_uid"])
    transplant_module = common.EXPERIMENT_ROOT / "blender_appearance_pbr_and_projection.py"
    entry = {
        "family": family, "uid": uid, "donor_uid": provenance["donor_uid"],
        "donor_family": provenance["donor_family"],
        "pair_direction": provenance["pair_direction"],
        "environment": environment, "rollout": rollout, "case": key,
        "donor_transplant_at_render": donor_glb.is_file(),
        "camera_target": camera_target, "camera_scale": camera_scale,
        "variants": {},
    }
    if args.dry_run:
        return [entry]
    for variant in VARIANTS:
        render_dir = target / "gallery" / f"{environment}_rollout_{rollout:02d}" / variant
        video = render_dir / f"rollout_00_{args.mode}.mp4"
        if video.is_file() and not args.overwrite:
            entry["variants"][variant] = {"status": "skipped", "video": str(video.relative_to(root)),
                                          "p_soft": case[variant]["p_soft"], "route": case[variant]["route_name"]}
            continue
        result = common.render_case(
            trajectories[variant], metadata_path, render_dir,
            mesh_path=common.glb_path_for_uid(uid), mode=args.mode, resolution=args.resolution,
            source_rollout_index=rollout, camera_view="three_quarter",
            camera_target=camera_target, camera_scale=camera_scale, keep_frames=False,
            donor_mesh_file=donor_glb if variant == "donor_material" else None,
            donor_material_module=transplant_module if variant == "donor_material" else None,
        )
        if not result.get("ok"):
            entry["variants"][variant] = {"status": "failed", "error": str(result.get("stderr_tail", ""))[:400]}
            continue
        entry["variants"][variant] = {
            "status": "rendered", "video": str(video.relative_to(root)),
            "p_soft": case[variant]["p_soft"], "route": case[variant]["route_name"],
        }
    entry["change"] = case["change"]
    print(f"  {family}/{uid[:10]} {key}  {provenance['pair_direction']}", flush=True)
    return [entry]


if __name__ == "__main__":
    raise SystemExit(main())
