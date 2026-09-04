#!/usr/bin/env python3
"""Render the autoregressive and one-shot predictions side by side.

The experiment's own render pass produced only the fixed-reference variant, and
framed it to itself. The gallery needs the pair: five-frame autoregressive
chunks beside the single 60-frame prediction, on one shared camera so the two
panes can be compared rather than merely placed next to each other.

Cases come from ``selection.json``, so this never renders a rollout outside the
reported cohort.

  conda run -n mpm-dino-poc python \\
    experiments/generalisation_stress_test_v1/render_autoregressive_gallery.py --limit 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common


RUN_ROOT = common.REPO_ROOT / "runs" / "evaluation_generalisation_stress_test_v1"
EXPERIMENT_ROOT = RUN_ROOT / "autoregressive_rollout"
# fixed_reference is the autoregressive variant; one_shot is the 60-frame call.
VARIANTS = {
    "fixed_reference": "fixed_reference_trajectory.npz",
    "one_shot": "one_shot_trajectory.npz",
}


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--experiment-root", type=Path, default=EXPERIMENT_ROOT)
    value.add_argument("--mode", default="mesh", choices=("mesh", "overlay", "points"))
    value.add_argument("--resolution", type=int, default=512)
    value.add_argument("--limit", type=int, help="Render at most this many cases")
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
    root = args.experiment_root.resolve()
    selection = json.loads((RUN_ROOT / "selection.json").read_text())
    wanted = {
        (item["uid"], rollout)
        for item in selection["selected"] for rollout in item["selected_rollouts"]
    }

    jobs = []
    for path in sorted(root.rglob("rollout_*/provenance.json")):
        provenance = json.loads(path.read_text())
        if (provenance["uid"], provenance["rollout"]) not in wanted:
            continue
        if provenance.get("status") != "success":
            continue
        if all((path.parent / name).is_file() for name in VARIANTS.values()):
            jobs.append((path.parent, provenance))
    # Spread the limited budget across groups rather than taking the first few
    # of one family.
    jobs.sort(key=lambda item: (item[1]["family"], item[1]["environment"], item[1]["uid"]))
    if args.limit:
        seen, chosen = set(), []
        for case in jobs:
            key = f"{case[1]['family']}_{case[1]['environment']}"
            if key in seen:
                continue
            seen.add(key)
            chosen.append(case)
            if len(chosen) == args.limit:
                break
        jobs = chosen or jobs[:args.limit]

    if args.dry_run:
        print(json.dumps({"cases": [
            f"{p['family']}/{p['uid'][:10]}/{p['environment']}/rollout_{p['rollout']:02d}" for _, p in jobs
        ]}, indent=2))
        return 0

    rendered = skipped = failed = 0
    report = []
    for case_dir, provenance in jobs:
        trajectories = {name: case_dir / file for name, file in VARIANTS.items()}
        camera_target, camera_scale = shared_camera(list(trajectories.values()))
        metadata_path = common.metadata_path_for(provenance["uid"], provenance["environment"])
        mesh_path = common.glb_path_for_uid(provenance["uid"])
        entry = {
            "case": str(case_dir.relative_to(root)), "family": provenance["family"],
            "environment": provenance["environment"], "uid": provenance["uid"],
            "rollout": provenance["rollout"], "camera_target": camera_target,
            "camera_scale": camera_scale, "variants": {},
        }
        for name, trajectory in trajectories.items():
            render_dir = case_dir / f"gallery_{name}"
            video = render_dir / f"rollout_00_{args.mode}.mp4"
            if video.is_file() and not args.overwrite:
                skipped += 1
                entry["variants"][name] = {"status": "skipped", "video": str(video.relative_to(root))}
                continue
            result = common.render_case(
                trajectory, metadata_path, render_dir, mesh_path=mesh_path,
                mode=args.mode, resolution=args.resolution,
                source_rollout_index=provenance["rollout"], camera_view="three_quarter",
                camera_target=camera_target, camera_scale=camera_scale, keep_frames=False,
            )
            if not result.get("ok"):
                failed += 1
                entry["variants"][name] = {"status": "failed", "error": str(result.get("stderr_tail", ""))[:400]}
                continue
            rendered += 1
            entry["variants"][name] = {"status": "rendered", "video": str(video.relative_to(root))}
        report.append(entry)
        print(f"  {entry['case']}", flush=True)

    summary = {
        "experiment": "autoregressive_rollout", "mode": args.mode,
        "rendered": rendered, "skipped": skipped, "failed": failed,
        "shared_camera_per_case": True, "cases": report,
    }
    common.atomic_write_json(root / "gallery_render_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("rendered", "skipped", "failed")}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
