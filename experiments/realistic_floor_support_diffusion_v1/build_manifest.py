#!/usr/bin/env python3
"""Build an object-disjoint, pure-rigid realistic_1k floor manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


SEED = "dmm-realistic-floor-rigid-v1"
SPLIT_FRACTIONS = {"train": 0.8, "validation": 0.1, "test": 0.1}


def canonical_sha256(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def stable_order(uid: str) -> str:
    return hashlib.sha256(f"{SEED}:{uid}".encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--realistic-root", type=Path, default=Path("new_datasets/realistic_1k"))
    parser.add_argument("--legacy-manifest", type=Path, default=Path("data/manifests/uid_splits.json"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests/realistic_floor_rigid_v1.json"))
    args = parser.parse_args()
    catalog = json.loads((args.realistic_root / "dataset.json").read_text())
    legacy = json.loads(args.legacy_manifest.read_text())
    legacy_uids = set().union(*(
        set(legacy["splits"][split]["uids"]) for split in ("train", "validation", "test")
    ))
    eligible, excluded, reasons = [], [], Counter()
    for source in catalog["objects"]:
        uid = source["uid"]
        metadata_path = args.realistic_root / source["metadata"]
        sample_path = args.realistic_root / source["sample"]
        row_reasons = []
        if set(source["material_types"]) != {"rigid"}:
            row_reasons.append("not_pure_rigid")
        if not source["solver_contract_verified"]:
            row_reasons.append("solver_contract_unverified")
        if source["vlm_repair_count"]:
            row_reasons.append("vlm_repair_used")
        if uid in legacy_uids:
            row_reasons.append("legacy_uid")
        if not metadata_path.is_file() or not sample_path.is_file():
            row_reasons.append("missing_payload")
            metadata = None
        else:
            metadata = json.loads(metadata_path.read_text())
            if metadata["dino"]["valid_point_count"] < 512:
                row_reasons.append("dino_valid_below_25_percent")
        if row_reasons:
            reasons.update(row_reasons)
            excluded.append({"uid": uid, "reasons": sorted(set(row_reasons))})
            continue
        rollouts = metadata["force"]["point_force_rollouts"]
        if len(rollouts) != 8 or any(item.get("action_type") != "impulse" for item in rollouts):
            raise ValueError(f"unexpected impulse contract for {uid}")
        eligible.append({
            "uid": uid,
            "cohort": "rigid_only",
            "material_types_for_sampling_and_audit_only": ["rigid"],
            "material_categories_for_sampling_and_audit_only": source["material_categories"],
            "source_root": "realistic_1k",
            "sample": source["sample"],
            "metadata": source["metadata"],
            "point_count": source["point_count"],
            "frame_count": source["frame_count"],
            "trajectory_count": source["trajectory_count"],
            "dino_valid_point_count": metadata["dino"]["valid_point_count"],
            "force_action": "impulse",
            "floor_z_m": metadata["coordinate_system"]["floor_z_m"],
        })
    eligible.sort(key=lambda row: stable_order(row["uid"]))
    count = len(eligible)
    validation_count = round(count * SPLIT_FRACTIONS["validation"])
    test_count = round(count * SPLIT_FRACTIONS["test"])
    train_count = count - validation_count - test_count
    splits = {
        "train": eligible[:train_count],
        "validation": eligible[train_count:train_count + validation_count],
        "test": eligible[train_count + validation_count:],
    }
    sets = [{row["uid"] for row in rows} for rows in splits.values()]
    if any(left & right for index, left in enumerate(sets) for right in sets[index + 1:]):
        raise RuntimeError("UID leakage across splits")
    payload = {
        "schema_version": 1,
        "name": "dmm_realistic_floor_rigid_v1",
        "selection_seed": SEED,
        "purpose": "architecture-preserving floor-only shared-support diffusion transfer",
        "source_roots": ["realistic_1k"],
        "selection_policy": {
            "pure_rigid_only": True,
            "require_solver_contract_verified": True,
            "require_zero_vlm_repairs": True,
            "minimum_dino_valid_points": 512,
            "exclude_all_legacy_split_uids": True,
            "all_eight_impulse_rollouts_per_uid": True,
            "object_disjoint_split_fractions": SPLIT_FRACTIONS,
        },
        "splits": splits,
        "counts": {
            "source_objects": len(catalog["objects"]),
            "eligible_uids": count,
            "selected_uids": {split: len(rows) for split, rows in splits.items()},
            "selected_trajectories": {
                split: sum(row["trajectory_count"] for row in rows)
                for split, rows in splits.items()
            },
            "excluded_reason_occurrences": dict(sorted(reasons.items())),
        },
        "sealed_test_policy": "test UIDs are listed for integrity checks but not loaded during development",
        "excluded": sorted(excluded, key=lambda row: row["uid"]),
    }
    payload["manifest_content_sha256"] = canonical_sha256(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **payload["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
