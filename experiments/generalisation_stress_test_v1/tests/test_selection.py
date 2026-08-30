"""Unit tests for select_test_uids.py against a small synthetic manifest
fixture. Verifies: eligibility filtering (both-environment presence AND
>=4 common retained_rollouts), lexicographic sort before sampling, the
exact seeded random.Random(20260828) draw order (soft sampled first, then
rigid, from the SAME rng instance), selected_rollouts = the fixed pair
sorted(SELECTED_ROLLOUT_INDICES) = [1, 6] (each must be present in the
uid's common rollouts), and that a tampered manifest_content_sha256 is
rejected rather than silently trusted.

Torch-free. Run via `python3 tests/_run_without_pytest.py tests/test_selection.py`
or normally under `pytest -q`.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import select_test_uids


def _content_hash(manifest_without_hash: dict) -> str:
    return hashlib.sha256(
        json.dumps(manifest_without_hash, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _build_fixture_manifest() -> dict:
    def row(uid, cohort, floor_rollouts, box_rollouts=None):
        environments = {"floor": {"retained_rollouts": floor_rollouts}}
        if box_rollouts is not None:
            environments["box"] = {"retained_rollouts": box_rollouts}
        return {"uid": uid, "cohort": cohort, "environments": environments}

    rows = [
        # soft_inclusive: s1..s4 eligible (common = {1,2,3,4,5,6,7}, includes
        # both fixed rollout indices 1 and 6 that build_selection() now requires)
        row("s1", "soft_inclusive", [0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]),
        row("s2", "soft_inclusive", [0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]),
        row("s3", "soft_inclusive", [0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]),
        row("s4", "soft_inclusive", [0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]),
        # s5: missing box environment entirely -> ineligible
        row("s5", "soft_inclusive", [0, 1, 2, 3, 4, 5, 6, 7]),
        # rigid_only: r1..r4 eligible (common = {1,2,3,4,5,6,7})
        row("r1", "rigid_only", [0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]),
        row("r2", "rigid_only", [0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]),
        row("r3", "rigid_only", [0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]),
        row("r4", "rigid_only", [0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]),
        # r5: both environments present but only 3 common rollouts -> ineligible
        row("r5", "rigid_only", [0, 1, 2], [0, 1, 2]),
        # a train-split row that must never be considered even though it
        # would otherwise be eligible
        row("train1", "soft_inclusive", [0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]),
    ]
    train_rows = [r for r in rows if r["uid"] == "train1"]
    test_rows = [r for r in rows if r["uid"] != "train1"]

    manifest = {
        "name": "dmm_rigid_multiboundary_v2",
        "splits": {"test": test_rows, "train": train_rows},
    }
    manifest["manifest_content_sha256"] = _content_hash(manifest)
    return manifest


def _write_manifest(manifest: dict) -> Path:
    tmp_dir = Path(tempfile.mkdtemp(prefix="selection_test_"))
    path = tmp_dir / "fixture_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_eligibility_excludes_missing_environment_and_short_overlap():
    manifest = _build_fixture_manifest()
    path = _write_manifest(manifest)
    selection = select_test_uids.build_selection(path)

    assert selection["eligible_uids"]["soft_inclusive"] == ["s1", "s2", "s3", "s4"]
    assert selection["eligible_uids"]["rigid_only"] == ["r1", "r2", "r3", "r4"]
    # s5 (no box env) and r5 (only 3 common rollouts) must be excluded
    for uid in ("s5", "r5", "train1"):
        assert uid not in selection["eligible_uids"]["soft_inclusive"]
        assert uid not in selection["eligible_uids"]["rigid_only"]


def test_seeded_draw_matches_independently_computed_order():
    # Independently verified: random.Random(20260828).sample(['s1','s2','s3','s4'], 3)
    # then .sample(['r1','r2','r3','r4'], 3) on the SAME rng instance (soft first).
    expected_soft = ["s3", "s2", "s1"]
    expected_rigid = ["r3", "r2", "r1"]

    manifest = _build_fixture_manifest()
    path = _write_manifest(manifest)
    selection = select_test_uids.build_selection(path)

    assert selection["selected_uids"]["soft_inclusive"] == expected_soft
    assert selection["selected_uids"]["rigid_only"] == expected_rigid
    assert selection["selection_seed"] == select_test_uids.common.SELECTION_SEED


def test_selected_rollouts_are_the_fixed_pair_one_and_six():
    manifest = _build_fixture_manifest()
    path = _write_manifest(manifest)
    selection = select_test_uids.build_selection(path)

    for record in selection["selected"]:
        assert record["selected_rollouts"] == [1, 6]
        assert record["eligible_common_rollouts"] == [1, 2, 3, 4, 5, 6, 7]
        assert record["family"] in ("soft", "rigid")


def test_selected_rollouts_raises_if_fixed_pair_not_available():
    # A uid whose common rollouts do not include index 6 must fail loudly
    # at selection time, not silently fall back to some other pair.
    manifest = _build_fixture_manifest()
    for row in manifest["splits"]["test"]:
        if row["uid"] == "s1":
            row["environments"]["floor"]["retained_rollouts"] = [0, 1, 2, 3, 4]
            row["environments"]["box"]["retained_rollouts"] = [1, 2, 3, 4, 5]
    manifest["manifest_content_sha256"] = _content_hash(
        {k: v for k, v in manifest.items() if k != "manifest_content_sha256"}
    )
    path = _write_manifest(manifest)
    try:
        select_test_uids.build_selection(path)
    except ValueError as exc:
        assert "requested rollout indices" in str(exc)
    else:
        raise AssertionError("expected ValueError when rollout 6 is unavailable")


def test_tampered_content_hash_is_rejected():
    manifest = _build_fixture_manifest()
    # Corrupt one row without recomputing the declared hash.
    manifest["splits"]["test"][0]["cohort"] = "rigid_only"
    path = _write_manifest(manifest)
    try:
        select_test_uids.build_selection(path)
    except ValueError as exc:
        assert "manifest_content_sha256 mismatch" in str(exc)
    else:
        raise AssertionError("expected ValueError for tampered manifest content hash")


def test_insufficient_eligible_uids_raises():
    manifest = _build_fixture_manifest()
    # Drop all but two eligible soft rows -> insufficient for DRAW_COUNT_PER_COHORT=3.
    manifest["splits"]["test"] = [
        r for r in manifest["splits"]["test"] if r["uid"] not in ("s3", "s4")
    ]
    manifest["manifest_content_sha256"] = _content_hash(
        {k: v for k, v in manifest.items() if k != "manifest_content_sha256"}
    )
    path = _write_manifest(manifest)
    try:
        select_test_uids.build_selection(path)
    except ValueError as exc:
        assert "insufficient eligible UIDs" in str(exc)
    else:
        raise AssertionError("expected ValueError for insufficient eligible UIDs")
