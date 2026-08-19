#!/usr/bin/env python3
"""Merge reviewed realistic and dedicated-soft paired catalogs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


NAME = "dmm_rigid_multiboundary_v2"
SEED = "dmm-rigid-multiboundary-final-v2"


def digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def order(uid: str, namespace: str) -> str:
    return hashlib.sha256(f"{SEED}:{namespace}:{uid}".encode()).hexdigest()


def representative_order(rows: list[dict], namespace: str) -> list[dict]:
    """Deterministic round-robin across audit-only material categories."""
    groups = defaultdict(list)
    for row in rows:
        categories = row["material_categories_for_sampling_and_audit_only"]
        primary = sorted(categories)[0] if categories else "unknown"
        groups[primary].append(row)
    for category, values in groups.items():
        values.sort(key=lambda row: order(row["uid"], f"{namespace}:{category}"))
    result = []
    while groups:
        for category in sorted(list(groups)):
            result.append(groups[category].pop(0))
            if not groups[category]:
                del groups[category]
    return result


def allocation(count: int) -> dict[str, int]:
    exact = {"train": .8 * count, "validation": .1 * count, "test": .1 * count}
    result = {key: int(value) for key, value in exact.items()}
    tie = {"validation": 0, "test": 1, "train": 2}
    for key in sorted(result, key=lambda key: (-(exact[key] - result[key]), tie[key]))[:count - sum(result.values())]:
        result[key] += 1
    return result


def distribute(rows: list[dict]) -> dict[str, list[dict]]:
    counts = allocation(len(rows))
    train = counts["train"]
    validation = train + counts["validation"]
    return {"train": rows[:train], "validation": rows[train:validation], "test": rows[validation:]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--realistic-catalog", type=Path, required=True)
    parser.add_argument("--soft-catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    realistic = json.loads(args.realistic_catalog.read_text())
    dedicated = json.loads(args.soft_catalog.read_text())
    realistic_rows = realistic["rows"]
    dedicated_rows = dedicated["rows"]

    # Dedicated pure-soft sources take precedence on the sole cross-source UID.
    soft_by_uid = {
        row["uid"]: row for row in dedicated_rows
        if row["cohort"] == "soft_inclusive"
        and row["material_types_for_sampling_and_audit_only"] == ["soft_solid"]
    }
    for row in realistic_rows:
        if row["cohort"] == "soft_inclusive" and row["uid"] not in soft_by_uid:
            soft_by_uid[row["uid"]] = row
    rigid_by_uid = {
        row["uid"]: row for row in realistic_rows
        if row["cohort"] == "rigid_only" and row["uid"] not in soft_by_uid
    }
    usable = min(len(soft_by_uid), len(rigid_by_uid))
    soft = representative_order(list(soft_by_uid.values()), "soft")[:usable]
    rigid = representative_order(list(rigid_by_uid.values()), "rigid")[:usable]
    soft_splits, rigid_splits = distribute(soft), distribute(rigid)
    splits = {
        split: sorted(soft_splits[split] + rigid_splits[split], key=lambda row: row["uid"])
        for split in ("train", "validation", "test")
    }
    manifest = {
        "schema_version": 2, "name": NAME, "selection_seed": SEED,
        "purpose": "final paired floor/box rigid path with reviewed breakup quarantine",
        "source_roots": sorted({
            environment["source_root"]
            for row in soft + rigid for environment in row["environments"].values()
        }),
        "selection_policy": {
            "paired_uids_only": True, "minimum_clean_rollouts_per_environment": 6,
            "global_family_sampling": "1:1 rigid:soft-inclusive",
            "corrector_population": "rigid_only", "environment_sampling": "1:1 floor:box",
            "soft_source_priority": "dedicated_pure_soft_then_realistic_soft_inclusive",
            "rigid_source": "realistic_pure_rigid_only",
            "material_stratification": "deterministic_primary-category_round-robin_audit_only",
            "manual_visual_exclusions": [
                "c100d8b9e4684e6e9be20c16c74cc257",
                "e3e4e5d289b145039a895bab2465308a",
            ],
            "test_split_is_sealed": True,
        },
        "views": {
            "rigid_global": {split: [row["uid"] for row in values] for split, values in splits.items()},
            "rigid_corrector": {
                split: [row["uid"] for row in values if row["cohort"] == "rigid_only"]
                for split, values in splits.items()
            },
        },
        "splits": splits,
        "counts": {
            "available_soft_uids": len(soft_by_uid), "available_realistic_rigid_uids": len(rigid_by_uid),
            "selected_per_cohort": usable,
            "selected_uids": {split: len(values) for split, values in splits.items()},
            "selected_by_cohort": {
                split: dict(Counter(row["cohort"] for row in values))
                for split, values in splits.items()
            },
        },
        "audit_catalogs": {
            "realistic": str(args.realistic_catalog), "dedicated_soft": str(args.soft_catalog),
        },
    }
    manifest["manifest_content_sha256"] = digest(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {
        "manifest": str(args.output), "manifest_content_sha256": manifest["manifest_content_sha256"],
        "counts": manifest["counts"], "test_payloads_loaded": False,
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
