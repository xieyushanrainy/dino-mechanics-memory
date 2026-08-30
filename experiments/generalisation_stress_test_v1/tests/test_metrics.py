"""Synthetic-input unit tests for common.py's torch-free geometry/statistics
metrics. Run with `python -m pytest -q` (mpm-dino-poc) or standalone via
`python3 tests/_run_without_pytest.py tests/test_metrics.py`."""
import numpy as np

import common


def test_so3_geodesic_distance_identity_is_zero():
    r = np.eye(3)
    assert common.so3_geodesic_distance(r, r) < 1e-9


def test_so3_geodesic_distance_known_angle():
    theta = np.pi / 3
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    distance = common.so3_geodesic_distance(np.eye(3), rot)
    assert abs(float(distance) - theta) < 1e-6


def test_jaccard_overlap_bounds():
    assert common.jaccard_overlap(["a", "b"], ["a", "b"]) == 1.0
    assert common.jaccard_overlap(["a"], ["b"]) == 0.0
    assert abs(common.jaccard_overlap(["a", "b", "c"], ["b", "c", "d"]) - 0.5) < 1e-9
    assert common.jaccard_overlap([], []) == 1.0


def test_cosine_distance_zero_for_identical_vectors():
    v = np.array([1.0, 2.0, 3.0])
    assert common.cosine_distance(v, v) < 1e-9


def test_cosine_distance_one_for_orthogonal_vectors():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(common.cosine_distance(a, b) - 1.0) < 1e-9


def test_mean_pointwise_cosine_distance_masks_invalid_rows():
    a = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    b = np.array([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    valid = np.array([True, False, False])
    # Only row 0 is valid and identical -> distance 0.
    assert common.mean_pointwise_cosine_distance(a, b, valid) < 1e-9


def test_radius_normalised_point_error_zero_for_identical_trajectories():
    pred = np.random.default_rng(0).normal(size=(5, 4, 3))
    mask = np.ones(4, dtype=bool)
    error = common.radius_normalised_point_error(pred, pred, mask, radius=2.0)
    assert np.allclose(error, 0.0)


def test_radius_normalised_point_error_scales_with_radius():
    pred = np.zeros((1, 2, 3))
    gt = np.zeros((1, 2, 3))
    gt[0, 0, 0] = 1.0  # one point offset by 1 metre
    mask = np.array([True, True])
    error_r1 = common.radius_normalised_point_error(pred, gt, mask, radius=1.0)
    error_r2 = common.radius_normalised_point_error(pred, gt, mask, radius=2.0)
    assert abs(error_r2[0] - error_r1[0] / 2.0) < 1e-9


def test_pearson_correlation_perfect_positive():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = 2 * a + 1
    assert abs(common.pearson_correlation(a, b) - 1.0) < 1e-9


def test_pearson_correlation_constant_series_is_nan():
    a = np.ones(5)
    b = np.arange(5.0)
    assert np.isnan(common.pearson_correlation(a, b))


def test_masked_com_ignores_masked_points():
    points = np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
    mask = np.array([True, False])
    com = common.masked_com(points, mask)
    assert np.allclose(com, [0.0, 0.0, 0.0])


def test_kabsch_rotation_series_recovers_known_rotation():
    rng = np.random.default_rng(1)
    n = 15
    reference = rng.normal(size=(n, 3))
    reference -= reference.mean(0)
    mask = np.ones(n, dtype=bool)
    theta = 0.7
    rot = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
    translation = np.array([2.0, -1.0, 0.5])
    points = (reference @ rot.T + translation)[None].repeat(2, axis=0)
    com, rotation = common.kabsch_rotation_series(reference, mask, points)
    assert np.allclose(com[0], translation, atol=1e-6)
    assert np.allclose(rotation[0], rot, atol=1e-5)


def test_min_boundary_distance_single_floor_plane():
    points = np.zeros((3, 4, 3))
    z_per_frame = np.array([0.1, 0.5, -0.2])
    points[..., 2] = z_per_frame[:, None]  # broadcast one z-height per frame across all 4 points
    mask = np.ones(4, dtype=bool)
    boundary_point = np.array([[0.0, 0.0, 0.0]])
    boundary_normal = np.array([[0.0, 0.0, 1.0]])
    boundary_mask = np.array([True])
    distance = common.min_boundary_distance(points, mask, boundary_point, boundary_normal, boundary_mask)
    assert np.allclose(distance, [0.1, 0.5, -0.2], atol=1e-9)


def test_inter_frame_velocity_first_frame_zero():
    points = np.stack([np.zeros((2, 3)), np.ones((2, 3))])
    mask = np.ones((2, 2), dtype=bool)
    velocity = common.inter_frame_velocity(points, mask)
    assert velocity[0] == 0.0
    assert velocity[1] > 0.0


def test_shift_plane_moves_along_normal():
    point = np.array([0.0, 0.0, 0.0])
    normal = np.array([0.0, 0.0, 1.0])
    moved = common.shift_plane(point, normal, 0.5)
    assert np.allclose(moved, [0.0, 0.0, 0.5])


def test_plane_intersects_points_detects_penetration():
    point = np.array([0.0, 0.0, 0.0])
    normal = np.array([0.0, 0.0, 1.0])
    points = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
    mask_ok = np.array([True, False])
    mask_bad = np.array([True, True])
    assert not common.plane_intersects_points(point, normal, points, mask_ok)
    assert common.plane_intersects_points(point, normal, points, mask_bad)


# ---------------------------------------------------------------------------
# Regression test for the predicted-trajectory video-speed bug: RichPrediction
# is a plain numpy-typed dataclass (no torch import at module scope in
# common.py), so it can be constructed directly here without a real model.
# See README's "Boundary intervention bugfixes" / render-fps section for the
# full writeup of the bug this guards against.
# ---------------------------------------------------------------------------

def _fake_rich_prediction(num_frames=61, num_points=3):
    trajectory = np.zeros((1, num_frames, num_points, 3), dtype=np.float32)
    mask = np.ones(num_points, dtype=bool)
    zeros_future = np.zeros((num_frames - 2, num_points, 3), dtype=np.float32)
    return common.RichPrediction(
        trajectory=trajectory,
        p_soft=0.0,
        route=0,
        route_name="rigid",
        retrieved_uids=[],
        com=np.zeros((num_frames, 3), dtype=np.float32),
        rotation=np.tile(np.eye(3, dtype=np.float32), (num_frames, 1, 1)),
        reference_shape=np.zeros((num_points, 3), dtype=np.float32),
        radius=1.0,
        canonical_deformation=np.zeros((num_frames, num_points, 3), dtype=np.float32),
        envelope=np.zeros(num_frames, dtype=np.float32),
        phase_clock=np.zeros(num_frames, dtype=np.float32),
        causal_peak_future_frame=-1,
        pre_projection_future=zeros_future,
        post_projection_future=zeros_future,
        projection_displacement=zeros_future,
        active_point_mask=mask,
        dino_sha256="fake",
        minimum_signed_distance=0.0,
        mean_projection_fraction=0.0,
    )


def test_to_npz_arrays_times_are_scaled_by_dt_not_unit_spaced():
    # Regression test: to_npz_arrays() used to emit unit-spaced frame indices
    # (0, 1, 2, ...) as "times" regardless of the case's real dt. The Blender
    # renderer infers playback fps as round(1 / median(diff(times))), so
    # unit-spacing reads as 1 fps and a 61-frame trajectory renders as ~61
    # seconds instead of ~2 seconds at the dataset's real 30 fps (dt=1/30).
    prediction = _fake_rich_prediction(num_frames=61)
    dt = 1.0 / 30.0
    arrays = prediction.to_npz_arrays(dt=dt)
    times = arrays["times"]
    assert times.shape == (61,)
    assert np.isclose(times[0], 0.0)
    assert np.isclose(times[1], dt, atol=1e-6)
    assert np.isclose(times[-1], 60 * dt, atol=1e-4)
    # this is exactly what the renderer's own fps-inference formula computes:
    inferred_fps = round(1.0 / np.median(np.diff(times)))
    assert inferred_fps == 30


def test_to_npz_arrays_default_dt_also_yields_30fps():
    # The default argument is a safety net matching this dataset's actual
    # fps, in case some future caller forgets to pass the case's own dt.
    prediction = _fake_rich_prediction(num_frames=61)
    arrays = prediction.to_npz_arrays()
    inferred_fps = round(1.0 / np.median(np.diff(arrays["times"])))
    assert inferred_fps == 30


def test_to_npz_arrays_rejects_the_old_unit_spacing_bug():
    # Directly demonstrates the bug this fix replaces: unit-spaced times
    # (equivalent to dt=1.0) infer as 1 fps, not 30 -- this is the exact
    # mechanism that produced ~61-second videos for a 61-frame trajectory.
    prediction = _fake_rich_prediction(num_frames=61)
    buggy_times = np.arange(61, dtype=np.float32)  # what the old code emitted
    buggy_inferred_fps = round(1.0 / np.median(np.diff(buggy_times)))
    assert buggy_inferred_fps == 1
    fixed_times = prediction.to_npz_arrays(dt=1.0 / 30.0)["times"]
    fixed_inferred_fps = round(1.0 / np.median(np.diff(fixed_times)))
    assert fixed_inferred_fps == 30
