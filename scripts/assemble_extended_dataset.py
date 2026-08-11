#!/usr/bin/env python3
"""Build the frozen v1 selection manifest for external-force adaptation.

This script selects metadata and paths only. It does not copy or rewrite raw
trajectory payloads and it never opens legacy trajectory files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


SELECTION_SEED = "dmm-external-force-v1"
SUPPORTED_TYPES = frozenset({"rigid", "soft_solid"})
EXCLUDED_TYPES = frozenset({"cloth", "granular", "liquid"})
SPLIT_COUNTS = {
    "train": {"soft_inclusive": 80, "rigid_only": 40},
    "validation": {"soft_inclusive": 10, "rigid_only": 5},
    "test": {"soft_inclusive": 8, "rigid_only": 4},
}


def stable_order(uid: str, namespace: str) -> str:
    return hashlib.sha256(f"{SELECTION_SEED}:{namespace}:{uid}".encode()).hexdigest()


def canonical_sha256(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--realistic-root", type=Path, required=True)
    parser.add_argument("--kubric-root", type=Path, required=True)
    parser.add_argument("--legacy-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    catalog_path = args.realistic_root / "dataset.json"
    catalog = json.loads(catalog_path.read_text())
    legacy = json.loads(args.legacy_manifest.read_text())
    legacy_uids = {
        split: set(legacy["splits"][split]["uids"])
        for split in ("train", "validation", "test")
    }

    eligible: dict[str, list[dict]] = {"soft_inclusive": [], "rigid_only": []}
    exclusions = Counter()
    excluded_rows = []
    for row in catalog["objects"]:
        uid = row["uid"]
        metadata_path = args.realistic_root / row["metadata"]
        sample_path = args.realistic_root / row["sample"]
        metadata = json.loads(metadata_path.read_text())
        material_types = frozenset(row["material_types"])
        reasons = []
        if not row["solver_contract_verified"]:
            reasons.append("solver_contract_unverified")
        if material_types & EXCLUDED_TYPES or not material_types <= SUPPORTED_TYPES:
            reasons.append("unsupported_material_family")
        if row["vlm_repair_count"]:
            reasons.append("vlm_repair_used")
        if metadata["dino"]["valid_point_count"] < 512:
            reasons.append("dino_valid_below_25_percent")
        for split, uids in legacy_uids.items():
            if uid in uids:
                reasons.append(f"legacy_{split}_uid")
        if not metadata_path.is_file() or not sample_path.is_file():
            reasons.append("missing_payload")

        cohort = (
            "soft_inclusive" if "soft_solid" in material_types
            else "rigid_only" if material_types == {"rigid"}
            else None
        )
        if reasons or cohort is None:
            for reason in reasons or ["unsupported_material_family"]:
                exclusions[reason] += 1
            excluded_rows.append({"uid": uid, "reasons": sorted(set(reasons))})
            continue

        force_rollouts = metadata["force"]["point_force_rollouts"]
        if len(force_rollouts) != 8 or any(
            force.get("action_type") != "impulse" for force in force_rollouts
        ):
            raise ValueError(f"unexpected force contract for {uid}")
        eligible[cohort].append({
            "uid": uid,
            "cohort": cohort,
            "material_types_for_sampling_and_audit_only": sorted(material_types),
            "material_categories_for_sampling_and_audit_only": row["material_categories"],
            "sample": row["sample"],
            "metadata": row["metadata"],
            "point_count": row["point_count"],
            "frame_count": row["frame_count"],
            "trajectory_count": row["trajectory_count"],
            "dino_valid_point_count": metadata["dino"]["valid_point_count"],
            "force_action": "impulse",
            "floor_z_m": metadata["coordinate_system"]["floor_z_m"],
        })

    for cohort in eligible:
        eligible[cohort].sort(key=lambda row: stable_order(row["uid"], cohort))

    selected = {split: [] for split in SPLIT_COUNTS}
    offsets = Counter()
    for split, counts in SPLIT_COUNTS.items():
        for cohort, count in counts.items():
            start = offsets[cohort]
            chosen = eligible[cohort][start:start + count]
            if len(chosen) != count:
                raise ValueError(f"insufficient {cohort} candidates for {split}")
            selected[split].extend(chosen)
            offsets[cohort] += count
        selected[split].sort(key=lambda row: row["uid"])

    split_uid_sets = [{row["uid"] for row in rows} for rows in selected.values()]
    if any(a & b for index, a in enumerate(split_uid_sets) for b in split_uid_sets[index + 1:]):
        raise ValueError("UID leakage across assembled splits")
    if any(set().union(*split_uid_sets) & uids for uids in legacy_uids.values()):
        raise ValueError("legacy UID leakage into assembled dataset")

    kubric_h5 = sorted(args.kubric_root.glob("dino_train/*.h5"))
    payload = {
        "schema_version": 1,
        "name": "dmm_external_force_v1",
        "selection_seed": SELECTION_SEED,
        "purpose": "mixed rigid-soft impulse-and-floor adaptation without family inference inputs",
        "source_contract": {
            "included": "new_datasets/realistic_1k",
            "deferred": "new_datasets/kubric_data",
            "raw_payloads_copied": False,
            "legacy_trajectories_opened": False,
        },
        "selection_policy": {
            "included_physical_types": sorted(SUPPORTED_TYPES),
            "excluded_physical_types": sorted(EXCLUDED_TYPES),
            "require_solver_contract_verified": True,
            "require_zero_vlm_repairs": True,
            "minimum_dino_valid_points": 512,
            "exclude_all_legacy_split_uids": True,
            "soft_to_rigid_uid_ratio": "2:1",
            "all_eight_impulse_rollouts_per_uid": True,
            "family_metadata_is_sampling_and_audit_only": True,
        },
        "memory_bank_candidate_policy": {
            "source_split": "train",
            "soft_inclusive_uids": 80,
            "rigid_only_uids": 40,
            "note": "candidate scope only; current phase derivation and fixed-20 bank builder are not used",
        },
        "counts": {
            "eligible_before_ratio_selection": {key: len(value) for key, value in eligible.items()},
            "selected_uids": {split: len(rows) for split, rows in selected.items()},
            "selected_trajectories": {
                split: sum(row["trajectory_count"] for row in rows)
                for split, rows in selected.items()
            },
            "excluded_reason_occurrences": dict(sorted(exclusions.items())),
            "kubric_scenes_deferred": len(kubric_h5),
        },
        "kubric_compatibility": {
            "scene_count": len(kubric_h5),
            "frame_count": 24,
            "point_count_per_scene": 2048,
            "scope": "multi-object rigid scenes",
            "reason_deferred": [
                "24 frames do not match the fixed 61-frame/59-target horizon",
                "scene-level points must be separated into single-object samples",
                "no explicit impulse intervention matching realistic_1k",
                "requires a reviewed adapter and split policy before training use",
            ],
        },
        "splits": selected,
        "excluded": sorted(excluded_rows, key=lambda row: row["uid"]),
    }
    payload["manifest_content_sha256"] = canonical_sha256(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "manifest_content_sha256": payload["manifest_content_sha256"],
        "selected_uids": payload["counts"]["selected_uids"],
        "selected_trajectories": payload["counts"]["selected_trajectories"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
