#!/usr/bin/env python3
"""Deterministic, seeded selection of the sealed-test UIDs and rollout indices
used by every experiment in this package.

This script is intentionally torch-free: it only reads the frozen JSON
manifest (data/manifests/rigid_multiboundary_v2.json) and never touches a
trajectory payload (.npz) or a model prediction, matching the plan's
requirement that selection happens "before rendering or inspecting
predictions". Freezes runs/evaluation_generalisation_stress_test_v1/selection.json.

Usage:
    python3 select_test_uids.py [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SOFT_COHORT = "soft_inclusive"
RIGID_COHORT = "rigid_only"
DRAW_COUNT_PER_COHORT = 3
MIN_COMMON_ROLLOUTS = 4
# Reduced from 4 to 2 rollouts per UID (per user request) to shrink
# per-experiment wall-clock. Fixed indices, not "first N" -- rollout_01 and
# rollout_06 (matching this codebase's own "rollout_{index:02d}" directory
# naming) rather than the two lowest indices, so the pair is a specific,
# reproducible choice rather than an implicit default.
ROLLOUTS_TAKEN = 2
SELECTED_ROLLOUT_INDICES = (1, 6)


def validate_manifest_content_hash(manifest: dict) -> str:
    """Replicates dino_mechanics_memory.data.load_manifest's content-hash check
    for the special dmm_* manifest names, without importing torch."""
    claimed = manifest.get("manifest_content_sha256")
    content = dict(manifest)
    content.pop("manifest_content_sha256", None)
    actual = hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if claimed != actual:
        raise ValueError(
            f"manifest_content_sha256 mismatch: claimed={claimed} actual={actual}. "
            "Refusing to select from an unverified manifest."
        )
    return actual


def common_rollouts(row: dict) -> list[int] | None:
    environments = row.get("environments", {})
    floor = environments.get("floor")
    box = environments.get("box")
    if floor is None or box is None:
        return None
    common_ids = sorted(set(floor["retained_rollouts"]) & set(box["retained_rollouts"]))
    if len(common_ids) < MIN_COMMON_ROLLOUTS:
        return None
    return common_ids


def eligible_uids(rows: list[dict], cohort: str) -> tuple[list[str], dict[str, list[int]]]:
    uids = []
    rollouts_by_uid = {}
    for row in rows:
        if row["cohort"] != cohort:
            continue
        rollouts = common_rollouts(row)
        if rollouts is None:
            continue
        uids.append(row["uid"])
        rollouts_by_uid[row["uid"]] = rollouts
    return sorted(uids), rollouts_by_uid


def build_selection(manifest_path: Path) -> dict:
    manifest_text = manifest_path.read_text()
    manifest = json.loads(manifest_text)
    if manifest.get("name") != "dmm_rigid_multiboundary_v2":
        raise ValueError(f"unexpected manifest name: {manifest.get('name')!r}")
    declared_hash = validate_manifest_content_hash(manifest)
    file_hash = common.file_sha256(manifest_path)

    test_rows = manifest["splits"]["test"]
    soft_eligible, soft_rollouts = eligible_uids(test_rows, SOFT_COHORT)
    rigid_eligible, rigid_rollouts = eligible_uids(test_rows, RIGID_COHORT)

    if len(soft_eligible) < DRAW_COUNT_PER_COHORT or len(rigid_eligible) < DRAW_COUNT_PER_COHORT:
        raise ValueError(
            f"insufficient eligible UIDs: soft={len(soft_eligible)} rigid={len(rigid_eligible)}, "
            f"need >= {DRAW_COUNT_PER_COHORT} each"
        )

    rng = random.Random(common.SELECTION_SEED)
    selected_soft = rng.sample(soft_eligible, DRAW_COUNT_PER_COHORT)
    selected_rigid = rng.sample(rigid_eligible, DRAW_COUNT_PER_COHORT)

    def uid_record(uid: str, cohort: str, rollouts_by_uid: dict) -> dict:
        eligible = rollouts_by_uid[uid]
        missing = [r for r in SELECTED_ROLLOUT_INDICES if r not in eligible]
        if missing:
            raise ValueError(
                f"uid {uid}: requested rollout indices {missing} are not in "
                f"this uid's eligible common rollouts {eligible}"
            )
        return {
            "uid": uid,
            "cohort": cohort,
            "family": "soft" if cohort == SOFT_COHORT else "rigid",
            "eligible_common_rollouts": eligible,
            "selected_rollouts": sorted(SELECTED_ROLLOUT_INDICES),
        }

    selected_records = (
        [uid_record(uid, SOFT_COHORT, soft_rollouts) for uid in selected_soft]
        + [uid_record(uid, RIGID_COHORT, rigid_rollouts) for uid in selected_rigid]
    )

    return {
        "schema_version": 1,
        "experiment_version": common.EXPERIMENT_VERSION,
        "selection_seed": common.SELECTION_SEED,
        "algorithm": (
            "1) load manifest without trajectory payloads; 2) read only test rows; "
            "3) soft := cohort=='soft_inclusive', rigid := cohort=='rigid_only'; "
            "4) keep rows with both floor and box environments sharing >=4 common "
            "retained_rollouts; 5) sort eligible UIDs per cohort lexicographically; "
            "6) rng = random.Random(20260828); selected_soft = rng.sample(soft_eligible, 3); "
            "selected_rigid = rng.sample(rigid_eligible, 3) (same rng instance, soft drawn "
            "first then rigid); 7) per selected UID, rollout indices = the fixed "
            "pair sorted(SELECTED_ROLLOUT_INDICES) = [1, 6] (each must be present "
            "in sorted(floor_retained & box_retained), else the build fails)."
        ),
        "eligible_uids": {
            "soft_inclusive": soft_eligible,
            "rigid_only": rigid_eligible,
        },
        "eligible_common_rollouts": {
            "soft_inclusive": soft_rollouts,
            "rigid_only": rigid_rollouts,
        },
        "selected": selected_records,
        "selected_uids": {
            "soft_inclusive": selected_soft,
            "rigid_only": selected_rigid,
        },
        "manifest_path": str(manifest_path),
        "manifest_file_sha256": file_hash,
        "manifest_content_sha256": declared_hash,
        "selection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": "test",
        "sealed_test_authorized": True,
        "no_trajectory_payload_or_prediction_inspected_before_selection": True,
        "confirmation": (
            "This script reads only manifest JSON row metadata (uid, cohort, "
            "environments.*.retained_rollouts). No .npz trajectory payload, no "
            "model checkpoint, and no prediction was loaded or inspected while "
            "building this selection."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing frozen selection.json")
    parser.add_argument("--manifest", type=Path, default=common.DEFAULT_ARTIFACTS["manifest"])
    parser.add_argument("--output", type=Path, default=common.SELECTION_PATH)
    args = parser.parse_args()

    if args.output.is_file() and not args.force:
        existing = json.loads(args.output.read_text())
        print(f"selection.json already frozen at {args.output} (seed={existing.get('selection_seed')}).")
        print("Refusing to silently replace the frozen test selection. Pass --force to override deliberately.")
        return 0

    selection = build_selection(args.manifest.resolve())
    common.atomic_write_json(args.output, selection)
    print(f"Wrote frozen selection to {args.output}")
    print(json.dumps(selection["selected_uids"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
