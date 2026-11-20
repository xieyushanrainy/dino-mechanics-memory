#!/usr/bin/env python3
"""Validate the standalone C1 gallery's coverage and media references."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", default="c1_visualisation/dist")
    args = parser.parse_args()

    site = Path(args.site).resolve()
    catalog = json.loads((site / "catalog.json").read_text())
    objects = catalog["objects"]
    if catalog.get("oracleAssistedInference") is not False:
        raise RuntimeError("gallery must explicitly declare non-oracle inference")
    if len(objects) != 34 or any(item["family"] != "rigid" for item in objects):
        raise RuntimeError("gallery must contain exactly the original 34 rigid objects")

    split_counts = Counter(item["split"] for item in objects)
    if split_counts != {"train": 10, "validation": 13, "test": 11}:
        raise RuntimeError(f"unexpected object split counts: {split_counts}")

    missing = []
    rollout_counts = defaultdict(int)
    media_count = 0
    for item in objects:
        for boundary in ("floor", "box"):
            shots = item["environments"].get(boundary, [])
            if [shot["rollout"] for shot in shots] != [0, 1, 2, 3]:
                raise RuntimeError(
                    f"{item['uid']} {boundary} does not contain rollouts 0..3"
                )
            rollout_counts[boundary] += len(shots)
            for shot in shots:
                for key in ("force", "gtMesh", "predMesh", "predPoints"):
                    media_count += 1
                    if not (site / shot[key]).is_file():
                        missing.append(shot[key])
        for view in item.get("views", []):
            media_count += 1
            if not (site / view["src"]).is_file():
                missing.append(view["src"])
    if missing:
        raise FileNotFoundError(f"{len(missing)} media files are missing: {missing[:8]}")
    if rollout_counts != {"floor": 136, "box": 136}:
        raise RuntimeError(f"unexpected rollout counts: {rollout_counts}")

    forbidden = [site / ".openai", site / "wrangler.toml"]
    if any(path.exists() for path in forbidden):
        raise RuntimeError("local site must not inherit an existing deployment identity")

    print(json.dumps({
        "site": str(site),
        "objects": len(objects),
        "rollouts": sum(rollout_counts.values()),
        "object_splits": dict(split_counts),
        "rollouts_by_boundary": dict(rollout_counts),
        "media_files_checked": media_count,
        "oracle_assisted_inference": False,
        "deployment_identity_present": False,
    }, indent=2))


if __name__ == "__main__":
    main()
