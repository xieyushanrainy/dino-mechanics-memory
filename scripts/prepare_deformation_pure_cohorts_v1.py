#!/usr/bin/env python3
"""Prepare the candidate pure-cohort deformation dataset from rigid v2.

This is a metadata-only operation. It reuses the frozen UID split and reviewed
clean-rollout ledger, retains floor episodes only, and never opens payloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

NAME = "dmm_deformation_pure_cohorts_v1_candidate"
SEED = "dmm-deformation-pure-cohorts-v1"


def canonical_hash(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def stable(uid: str, namespace: str) -> str:
    return hashlib.sha256(f"{SEED}:{namespace}:{uid}".encode()).hexdigest()


def representative_order(rows: list[dict], namespace: str) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        categories = row["material_categories_for_sampling_and_audit_only"]
        primary = sorted(categories)[0] if categories else "unknown"
        groups[primary].append(row)
    for category, values in groups.items():
        values.sort(key=lambda row: stable(row["uid"], f"{namespace}:{category}"))
    result = []
    while groups:
        for category in sorted(list(groups)):
            result.append(groups[category].pop(0))
            if not groups[category]:
                del groups[category]
    return result


def is_pure_packaged_soft(row: dict) -> bool:
    return (
        row["cohort"] == "soft_inclusive"
        and row["material_types_for_sampling_and_audit_only"] == ["soft_solid"]
        and row["environments"]["floor"]["source_root"]
        == "v4_resimulation_runs_150_floor_only_packaged"
    )


def floor_row(row: dict) -> dict:
    result = deepcopy(row)
    result["source_rigid_cohort"] = result.pop("cohort")
    result["cohort"] = (
        "pure_soft" if result["source_rigid_cohort"] == "soft_inclusive"
        else "pure_rigid"
    )
    result["environments"] = {"floor": result["environments"]["floor"]}
    return result


def structural_group_count(row: dict, dataset: Path) -> int:
    floor = row["environments"]["floor"]
    path = dataset / floor["source_root"] / floor["sample"]
    with np.load(path, allow_pickle=False) as arrays:
        return int(len(np.unique(arrays["point_structural_group_ids"])))


def select_split(
    rows: list[dict], split: str, dataset: Path,
) -> tuple[list[dict], list[dict]]:
    soft = [row for row in rows if is_pure_packaged_soft(row)]
    rigid = [row for row in rows if row["cohort"] == "rigid_only"]
    exclusions = []
    if split == "train":
        if len(soft) != 61:
            raise ValueError(f"expected 61 pure-soft train UIDs, found {len(soft)}")
        single_group_rigid = []
        for row in rigid:
            count = structural_group_count(row, dataset)
            if count == 1:
                row = deepcopy(row)
                row["structural_group_count_audit"] = count
                single_group_rigid.append(row)
            else:
                exclusions.append({
                    "uid": row["uid"],
                    "reason": "multiple_rigid_structural_groups",
                    "structural_group_count": count,
                })
        rigid = single_group_rigid
        rigid = representative_order(rigid, f"{split}:rigid")[:len(soft)]
        if len(rigid) != len(soft):
            raise ValueError("insufficient single-structural-group rigid controls")
    elif len(soft) != len(rigid):
        raise ValueError(
            f"expected balanced frozen {split} cohorts, found {len(soft)} and {len(rigid)}"
        )
    selected = [floor_row(row) for row in soft + rigid]
    if split == "train" and any(
        0 not in row["environments"]["floor"]["retained_rollouts"]
        for row in selected
    ):
        raise ValueError("Single-0 requires clean retained floor rollout zero")
    return sorted(selected, key=lambda row: row["uid"]), exclusions


def visual_representatives(rows: list[dict], split: str, count: int = 3) -> dict:
    result = {}
    for cohort in ("pure_soft", "pure_rigid"):
        candidates = [row for row in rows if row["cohort"] == cohort]
        result[cohort] = [
            row["uid"] for row in representative_order(
                candidates, f"visual:{split}:{cohort}",
            )[:count]
        ]
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    source = json.loads(args.source_manifest.read_text())
    if source.get("name") != "dmm_rigid_multiboundary_v2":
        raise ValueError("candidate must derive from frozen rigid_multiboundary_v2")
    selected = {
        split: select_split(source["splits"][split], split, args.dataset)
        for split in ("train", "validation", "test")
    }
    splits = {split: value[0] for split, value in selected.items()}
    uid_sets = [{row["uid"] for row in splits[split]} for split in splits]
    if any(left & right for index, left in enumerate(uid_sets) for right in uid_sets[index + 1:]):
        raise ValueError("UID leakage across deformation splits")

    manifest = {
        "schema_version": 3,
        "name": NAME,
        "status": "candidate_not_frozen",
        "selection_seed": SEED,
        "purpose": (
            "floor-only deformation training with separate pure-soft and "
            "pure-rigid object cohorts"
        ),
        "derived_from": {
            "manifest": str(args.source_manifest),
            "manifest_content_sha256": source["manifest_content_sha256"],
            "split_policy": "reuse_frozen_rigid_v2_UID_assignments",
            "reviewed_clean_rollouts_reused": True,
        },
        "source_roots": [
            "realistic_1k", "v4_resimulation_runs_150_floor_only_packaged",
        ],
        "selection_policy": {
            "environment": "floor_only",
            "pure_soft_source": "packaged rows with material types exactly [soft_solid]",
            "hybrid_soft_inclusive_excluded": True,
            "pure_rigid_source": "realistic rows with cohort rigid_only",
            "train_balance": "61 pure_soft : 61 pure_rigid",
            "validation_balance": "13 pure_soft : 13 pure_rigid",
            "test_balance": "12 pure_soft : 12 pure_rigid",
            "rigid_train_subselection": "audit-category round-robin then stable hash",
            "rigid_train_structural_group_requirement": "exactly one",
            "material_and_family_labels": "selection_and_audit_only_never_model_inputs",
            "minimum_clean_rollouts": 6,
            "rollout_zero_must_be_clean": True,
            "test_split_is_sealed": True,
        },
        "bank_candidate_policy": {
            "source_split": "train",
            "uids": [row["uid"] for row in splits["train"]],
            "uid_count": len(splits["train"]),
            "environment": "floor_only",
            "variants": {
                "single_0": "three phases from retained clean rollout zero",
                "multi_mean": (
                    "encode every retained clean floor rollout and average "
                    "corresponding valid phase token slots"
                ),
            },
            "deployment_tokens_per_uid": 96,
            "deployment_token_width": 128,
        },
        "views": {
            "deformation_query": {
                split: [row["uid"] for row in rows]
                for split, rows in splits.items()
            },
            "bank_sources": [row["uid"] for row in splits["train"]],
            "visualization_default": {
                split: visual_representatives(splits[split], split)
                for split in ("train", "validation")
            },
            "visualization_sealed_test_candidates": visual_representatives(
                splits["test"], "test",
            ),
        },
        "visualization_policy": {
            "default_splits": ["train", "validation"],
            "sealed_test_requires_explicit_flag": True,
            "visualization_is_evaluation_only": True,
            "test_must_not_influence_training_or_design": True,
        },
        "splits": splits,
        "counts": {
            "uids": {split: len(rows) for split, rows in splits.items()},
            "by_cohort": {
                split: dict(Counter(row["cohort"] for row in rows))
                for split, rows in splits.items()
            },
            "retained_floor_rollouts": {
                split: sum(
                    len(row["environments"]["floor"]["retained_rollouts"])
                    for row in rows
                )
                for split, rows in splits.items()
            },
        },
        "selection_audit": {
            "train_rigid_excluded_multiple_structural_groups": selected["train"][1],
        },
        "test_payloads_opened": False,
    }
    manifest["manifest_content_sha256"] = canonical_hash(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {
        "manifest": str(args.output),
        "status": manifest["status"],
        "manifest_content_sha256": manifest["manifest_content_sha256"],
        "counts": manifest["counts"],
        "visualization_default": manifest["views"]["visualization_default"],
        "test_payloads_opened": False,
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
