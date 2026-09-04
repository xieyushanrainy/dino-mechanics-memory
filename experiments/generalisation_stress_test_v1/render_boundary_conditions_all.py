#!/usr/bin/env python3
"""Render every boundary-intervention condition for the gallery.

``render_boundary_intervention.py`` renders the two or three conditions a thesis
figure needs. The gallery shows the whole sweep side by side, so this renders
all of them, and it fixes one camera per case.

That camera matters more than it looks. The trajectory renderer frames itself to
whatever trajectory it is handed, so a floor raised by half a radius would be
reframed and come out looking like the original. Here the framing is computed
once over the union of a case's conditions and forced on every render, which is
what makes the intervention visible.

The moved plane is drawn, not just simulated: each non-original condition gets a
patched metadata file so the floor or wall appears where the intervention put it.

  conda run -n mpm-dino-poc python \\
    experiments/generalisation_stress_test_v1/render_boundary_conditions_all.py \\
    --limit 1        # smoke test one case first
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common
import run_test_boundary_intervention as boundary


EXPERIMENT = "boundary_contact_intervention_v3"
# Mirrors the renderer's own rig, used to frame a case over all its conditions.
CAMERA_OFFSET = np.array([2.25, -2.25, 1.75])


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--experiment-root", type=Path,
                       default=common.REPO_ROOT / "runs/evaluation_generalisation_stress_test_v1" / EXPERIMENT)
    value.add_argument("--mode", default="overlay", choices=("overlay", "mesh", "points"))
    value.add_argument("--resolution", type=int, default=512)
    value.add_argument("--limit", type=int, help="Render at most this many cases")
    value.add_argument("--family", choices=("rigid", "soft"))
    value.add_argument("--environment", choices=("floor", "box"))
    value.add_argument("--uid", help="Render only this UID (prefix accepted)")
    value.add_argument("--rollout", type=int, help="Render only this rollout")
    value.add_argument(
        "--skip-control", action="store_true",
        help="Omit the unrelated-wall control condition",
    )
    value.add_argument("--overwrite", action="store_true")
    value.add_argument("--dry-run", action="store_true")
    return value


def case_camera(condition_dirs: list[Path]) -> tuple[list[float], float]:
    """Frame a case over the union of every condition it contains."""
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for directory in condition_dirs:
        with np.load(directory / "predicted_trajectory.npz", allow_pickle=False) as loaded:
            points = loaded["point_positions"].reshape(-1, 3)
        lower = np.minimum(lower, points.min(0))
        upper = np.maximum(upper, points.max(0))
    target = 0.5 * (lower + upper)
    return [float(v) for v in target], max(float(np.max(upper - lower)), 0.25)


def ordered_conditions(records: dict) -> list[str]:
    """Sweep order: most inward first, original in the middle, control last."""
    def rank(name: str) -> tuple:
        record = records[name]
        if name == "original":
            return (1, 0.0, name)
        if name.startswith("irrelevant_"):
            return (2, float(record.get("delta", 0.0)), name)
        return (0 if float(record.get("delta", 0.0)) < 0 else 2,
                float(record.get("delta", 0.0)), name)
    return sorted(records, key=rank)


def main() -> int:
    args = parser().parse_args()
    root = args.experiment_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"experiment root does not exist: {root}")

    cases = sorted(root.rglob("rollout_*/provenance.json"))
    jobs = []
    for path in cases:
        provenance = json.loads(path.read_text())
        if args.family and provenance["family"] != args.family:
            continue
        if args.environment and provenance["environment"] != args.environment:
            continue
        if args.uid and not provenance["uid"].startswith(args.uid):
            continue
        if args.rollout is not None and int(provenance["rollout"]) != args.rollout:
            continue
        if provenance.get("status") != "success":
            continue
        jobs.append((path.parent, provenance))
    if args.limit:
        jobs = jobs[:args.limit]

    if args.dry_run:
        print(json.dumps({
            "cases": len(jobs),
            "conditions": sum(len(p["conditions"]) for _, p in jobs),
            "by_group": {
                f"{p['family']}_{p['environment']}": sum(
                    1 for _, q in jobs if q["family"] == p["family"] and q["environment"] == p["environment"]
                ) for _, p in jobs
            },
        }, indent=2))
        return 0

    rendered = skipped = failed = 0
    report = []
    for case_dir, provenance in jobs:
        records = {item["condition"]: item for item in provenance["conditions"]
                   if item.get("status") == "success"
                   and not (args.skip_control and item["condition"].startswith("irrelevant_"))}
        conditions = ordered_conditions(records)
        directories = [case_dir / name for name in conditions]
        target, scale = case_camera(directories)
        base_metadata_path = common.metadata_path_for(provenance["uid"], provenance["environment"])
        base_metadata = json.loads(base_metadata_path.read_text(encoding="utf-8"))
        mesh_path = common.glb_path_for_uid(provenance["uid"])
        entry = {
            "case": str(case_dir.relative_to(root)), "family": provenance["family"],
            "environment": provenance["environment"], "uid": provenance["uid"],
            "rollout": provenance["rollout"], "camera_target": target,
            "camera_scale": scale, "conditions": [],
        }
        for name in conditions:
            record = records[name]
            condition_dir = case_dir / name
            render_dir = condition_dir / "render_gallery"
            video = render_dir / f"rollout_00_{args.mode}.mp4"
            if video.is_file() and not args.overwrite:
                skipped += 1
                entry["conditions"].append({"condition": name, "status": "skipped", "video": str(video.relative_to(root))})
                continue
            metadata_path = base_metadata_path
            if name != "original":
                point, normal = boundary._plane_point_normal_numpy(
                    provenance["uid"], provenance["environment"], record["plane"],
                )
                moved = point + float(record["delta"]) * normal
                override = boundary.patched_metadata_for_single_wall(base_metadata, record["plane"], moved)
                metadata_path = condition_dir / "metadata_override.json"
                common.atomic_write_json(metadata_path, override)
            result = common.render_case(
                condition_dir / "predicted_trajectory.npz", metadata_path, render_dir,
                mesh_path=mesh_path, mode=args.mode, resolution=args.resolution,
                source_rollout_index=provenance["rollout"], camera_view="three_quarter",
                camera_target=target, camera_scale=scale, keep_frames=False,
            )
            if not result.get("ok"):
                failed += 1
                entry["conditions"].append({"condition": name, "status": "failed",
                                            "error": str(result.get("stderr_tail", ""))[:400]})
                continue
            rendered += 1
            entry["conditions"].append({
                "condition": name, "status": "rendered", "plane": record.get("plane"),
                "delta": record.get("delta"),
                "video": str(video.relative_to(root)),
            })
        report.append(entry)
        print(f"  {entry['case']}  {len(entry['conditions'])} conditions", flush=True)

    summary = {
        "experiment": EXPERIMENT, "mode": args.mode, "resolution": args.resolution,
        "cases": len(report), "rendered": rendered, "skipped": skipped, "failed": failed,
        "shared_camera_per_case": True, "cases_detail": report,
    }
    common.atomic_write_json(root / "gallery_render_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("cases", "rendered", "skipped", "failed")}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
