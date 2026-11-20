#!/usr/bin/env python3
"""Assemble the standalone local C1 gallery without modifying the old site."""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from statistics import median


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-catalog", default="visualisation/publish/catalog.json")
    parser.add_argument("--source-site", default="visualisation/publish")
    parser.add_argument("--manifest", default="c1_visualisation/artifacts/gallery_manifest.json")
    parser.add_argument("--renders", default="c1_visualisation/renders")
    parser.add_argument("--template", default="c1_visualisation/src/index.html")
    parser.add_argument("--output", default="c1_visualisation/dist")
    args = parser.parse_args()

    source_catalog = json.loads(Path(args.source_catalog).read_text())
    inference = json.loads(Path(args.manifest).read_text())
    by_scene = {record["scene"]: record for record in inference["records"]}
    source_site = Path(args.source_site).resolve()
    renders = Path(args.renders).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    objects = []
    rollouts = 0
    for original in source_catalog["objects"]:
        if original["family"] != "rigid":
            continue
        item = {
            key: value for key, value in original.items()
            if key not in {"environments", "tags", "review", "error"}
        }
        item["family"] = "rigid"
        item["environments"] = {}
        item["tags"] = []
        item["review"] = None
        item["views"] = []
        for view in original.get("views", []):
            source = source_site / view["src"]
            relative = Path("media") / "objects" / original["uid"] / source.name
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            item["views"].append({"view": view["view"], "src": relative.as_posix()})

        all_shots = []
        for boundary, shots in original["environments"].items():
            published = []
            for old_shot in shots:
                rollout = int(old_shot["rollout"])
                scene = f"{original['uid']}__{boundary}__impulse_{rollout}"
                record = by_scene[scene]
                relative_root = (
                    Path("media") / original["split"] / "rigid" / original["uid"]
                    / boundary / f"r{rollout}"
                )
                destination_root = output / relative_root
                destination_root.mkdir(parents=True, exist_ok=True)
                assets = {
                    "gtMesh": source_site / old_shot["gtMesh"],
                    "force": source_site / old_shot["force"],
                    "predMesh": renders / original["split"] / "rigid" / original["uid"]
                                / boundary / f"r{rollout}" / "mesh" / "rollout_00_mesh.mp4",
                    "predPoints": renders / original["split"] / "rigid" / original["uid"]
                                  / boundary / f"r{rollout}" / "points" / "rollout_00_points.mp4",
                }
                missing = [str(path) for path in assets.values() if not path.exists()]
                if missing:
                    raise FileNotFoundError(f"missing gallery media for {scene}: {missing}")
                names = {
                    "gtMesh": "gt_mesh.mp4", "force": "force.webp",
                    "predMesh": "c1_mesh.mp4", "predPoints": "c1_points.mp4",
                }
                shot = {
                    "rollout": rollout,
                    "tags": [], "reviewed": False, "verdict": None,
                    "pointRmse": record["point_rmse_m"],
                    "comRmse": record["com_rmse_m"],
                    "rotationError": record["rotation_error_degrees"],
                    "selectionMode": record["selection_mode"],
                    "supportMargin": record["support_margin_radius"],
                    "supportArea": record["support_area_fraction"],
                    "physicsValid": record["physics_valid"],
                }
                for key, source in assets.items():
                    destination = destination_root / names[key]
                    shutil.copy2(source, destination)
                    shot[key] = (relative_root / names[key]).as_posix()
                published.append(shot)
                all_shots.append(shot)
                rollouts += 1
            item["environments"][boundary] = sorted(
                published, key=lambda shot: shot["rollout"],
            )
        item["error"] = {
            "pointRmseMedian": median(shot["pointRmse"] for shot in all_shots),
            "comRmseMedian": median(shot["comRmse"] for shot in all_shots),
            "rotationErrorMedian": median(shot["rotationError"] for shot in all_shots),
        }
        objects.append(item)

    catalog = {
        "title": "PhysTrace C1 rigid diffusion gallery",
        "generated": datetime.now(timezone.utc).isoformat(),
        "model": inference["model"],
        "selectionPolicy": inference["selection_policy"],
        "samples": inference["samples"],
        "oracleAssistedInference": False,
        "benchmarks": None,
        "counts": {"objects": len(objects), "rollouts": rollouts},
        "objects": objects,
    }
    (output / "catalog.json").write_text(json.dumps(catalog, indent=1) + "\n")
    shutil.copy2(args.template, output / "index.html")
    (output / "_headers").write_text(
        "/media/*\n  Cache-Control: public, max-age=31536000, immutable\n"
        "/catalog.json\n  Cache-Control: public, max-age=300\n"
    )
    print(json.dumps({
        "output": str(output), "objects": len(objects), "rollouts": rollouts,
        "model": catalog["model"], "oracle_assisted_inference": False,
    }, indent=2))


if __name__ == "__main__":
    main()
