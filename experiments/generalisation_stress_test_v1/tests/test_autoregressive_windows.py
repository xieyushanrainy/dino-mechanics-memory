"""Unit tests for the torch-free chunk/restart scheduling helpers in
run_test_autoregressive_rollout.py: chunk_takes() and
restart_frame_indices(). These define the 5-frame chunked-feedback
schedule for Experiment C and must exactly tile the 59 future frames
(frames 2..60 of the 61-frame trajectory; frames 0 and 1 are the observed
x0/x1 context) with no gaps or overlaps. The torch-dependent
run_chunked_rollout/compute_method_metrics/run_case functions in the same
module require a loaded harness and cannot be exercised here; they are
syntax-checked only and must be verified by the user in the mpm-dino-poc
environment.

Torch-free. Run via `python3 tests/_run_without_pytest.py tests/test_autoregressive_windows.py`
or normally under `pytest -q`.
"""
from __future__ import annotations

import common
import run_test_autoregressive_rollout as rtar


def test_chunk_takes_sums_to_future_frames():
    takes = rtar.chunk_takes()
    assert sum(takes) == common.FUTURE_FRAMES == 59


def test_chunk_takes_matches_hardcoded_schedule():
    # 59 = 11*5 + 4 -> eleven full 5-frame chunks, then one 4-frame remainder.
    assert rtar.chunk_takes() == [5] * 11 + [4]


def test_chunk_takes_all_within_chunk_size():
    takes = rtar.chunk_takes()
    assert all(0 < take <= rtar.CHUNK_SIZE for take in takes)
    # only the final chunk may be short
    assert all(take == rtar.CHUNK_SIZE for take in takes[:-1])
    assert takes[-1] <= rtar.CHUNK_SIZE


def test_restart_frame_indices_matches_hardcoded_schedule():
    assert rtar.restart_frame_indices() == [2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57]


def test_restart_frame_indices_length_matches_chunk_count():
    assert len(rtar.restart_frame_indices()) == len(rtar.chunk_takes())


def test_restart_frame_indices_start_after_observed_context():
    # Frames 0 and 1 are the observed x0/x1 context fed to every chunk's
    # start; the first predicted/restart frame is therefore frame 2.
    assert rtar.restart_frame_indices()[0] == 2


def test_restart_frame_indices_plus_final_take_reaches_total_frames():
    indices = rtar.restart_frame_indices()
    takes = rtar.chunk_takes()
    assert indices[-1] + takes[-1] == common.TOTAL_FRAMES == 61


def test_restart_frame_indices_are_strictly_increasing_and_tile_without_gaps():
    indices = rtar.restart_frame_indices()
    takes = rtar.chunk_takes()
    for i in range(len(indices) - 1):
        assert indices[i] + takes[i] == indices[i + 1]


def test_summary_bands_tile_frames_2_through_60_without_gaps_or_overlap():
    bands = sorted(rtar.SUMMARY_BANDS.values(), key=lambda span: span[0])
    assert bands[0][0] == 2
    assert bands[-1][1] == common.TOTAL_FRAMES == 61
    for (start_a, end_a), (start_b, end_b) in zip(bands, bands[1:]):
        assert end_a == start_b


def test_methods_tuple_has_five_distinct_entries_including_ground_truth_and_one_shot():
    assert len(rtar.METHODS) == len(set(rtar.METHODS)) == 5
    assert "ground_truth" in rtar.METHODS
    assert "one_shot" in rtar.METHODS
