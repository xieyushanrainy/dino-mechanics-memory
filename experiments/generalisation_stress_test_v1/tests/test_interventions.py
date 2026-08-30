"""Unit tests for the torch-free parts of run_test_boundary_intervention.py:
the condition schedules (floor_conditions/box_conditions), plane_index
lookup, and min_signed_distance_series's agreement with common.shift_plane
/ the raw signed-distance definition. The torch-dependent parts of that
module (build_modified_batch, check_rejection, run_condition, run_case)
operate on live model batches and cannot be exercised without torch/a
loaded harness; they are syntax-checked only and must be verified by the
user in the mpm-dino-poc environment.

Torch-free. Run via `python3 tests/_run_without_pytest.py tests/test_interventions.py`
or normally under `pytest -q`.
"""
from __future__ import annotations

import numpy as np

import common
import run_test_boundary_intervention as rtbi


def test_floor_conditions_names_and_deltas():
    radius = 2.0
    conditions = rtbi.floor_conditions(radius)
    names = [name for name, _ in conditions]
    assert names == [
        "original",
        "floor_lowered_0.25r",
        "floor_lowered_0.50r",
        "floor_raised_0.25r",
        "floor_raised_0.50r",
    ]
    deltas = dict(conditions)
    assert deltas["original"] is None
    assert deltas["floor_lowered_0.25r"] == -0.25 * radius
    assert deltas["floor_lowered_0.50r"] == -0.50 * radius
    assert deltas["floor_raised_0.25r"] == 0.25 * radius
    assert deltas["floor_raised_0.50r"] == 0.50 * radius


def test_box_conditions_uses_relevant_and_irrelevant_walls():
    radius = 1.5
    conditions = rtbi.box_conditions(radius, relevant_name="x_min", irrelevant_name="y_max")
    names = [name for name, _, _ in conditions]
    assert names == [
        "original",
        "relevant_wall_x_min_inward_0.25r",
        "relevant_wall_x_min_outward_0.25r",
        "relevant_wall_x_min_inward_0.50r",
        "relevant_wall_x_min_outward_0.50r",
        "irrelevant_wall_y_max_outward_0.50r",
    ]
    by_name = {name: (wall, delta) for name, wall, delta in conditions}
    assert by_name["original"] == (None, None)
    # every nearest-wall condition must reference nearest_name, never irrelevant_name
    for name in names[1:5]:
        wall, _ = by_name[name]
        assert wall == "x_min"
    # the irrelevant condition must reference irrelevant_name, not nearest_name
    wall, delta = by_name["irrelevant_wall_y_max_outward_0.50r"]
    assert wall == "y_max"
    assert delta == -0.50 * radius
    # inward vs outward signs: inward is positive delta, outward is negative
    assert by_name["relevant_wall_x_min_inward_0.25r"][1] == 0.25 * radius
    assert by_name["relevant_wall_x_min_outward_0.25r"][1] == -0.25 * radius


def test_box_conditions_all_six_have_distinct_names():
    conditions = rtbi.box_conditions(1.0, relevant_name="x_max", irrelevant_name="y_min")
    names = [name for name, _, _ in conditions]
    assert len(names) == len(set(names)) == 6


def test_plane_index_finds_by_name_and_raises_for_missing():
    # Manual monkeypatch (no pytest fixture dependency) so this test also
    # runs under tests/_run_without_pytest.py, not only real pytest.
    fake_planes = [
        {"name": "floor"},
        {"name": "x_min"},
        {"name": "x_max"},
        {"name": "y_min"},
        {"name": "y_max"},
    ]

    def fake_environment_source(uid, environment, split="test"):
        assert uid == "fake_uid"
        assert environment == "box"
        return {"boundary_planes": fake_planes}

    original = common.environment_source
    common.environment_source = fake_environment_source
    try:
        assert rtbi.plane_index("fake_uid", "box", "y_max") == 4
        assert rtbi.plane_index("fake_uid", "box", "floor") == 0
        try:
            rtbi.plane_index("fake_uid", "box", "z_min")
        except KeyError:
            pass
        else:
            raise AssertionError("expected KeyError for a plane name that is not present")
    finally:
        common.environment_source = original


def test_min_signed_distance_series_matches_manual_computation():
    # T=2 frames, N=3 points. Plane at z=0 with unit +z normal.
    points = np.zeros((2, 3, 3))
    points[0, :, 2] = [0.5, -0.2, 1.0]  # frame 0: min = -0.2
    points[1, :, 2] = [0.1, 0.3, 0.05]  # frame 1: min = 0.05
    mask = np.array([True, True, True])
    point = np.array([0.0, 0.0, 0.0])
    normal = np.array([0.0, 0.0, 1.0])
    result = rtbi.min_signed_distance_series(points, mask, point, normal)
    assert np.allclose(result, [-0.2, 0.05], atol=1e-9)


def test_min_signed_distance_series_respects_mask():
    # Masked-out point has the most negative z; it must be excluded from the min.
    points = np.zeros((1, 3, 3))
    points[0, :, 2] = [-5.0, 0.4, 0.9]
    mask = np.array([False, True, True])
    point = np.array([0.0, 0.0, 0.0])
    normal = np.array([0.0, 0.0, 1.0])
    result = rtbi.min_signed_distance_series(points, mask, point, normal)
    assert np.allclose(result, [0.4], atol=1e-9)


def test_min_signed_distance_series_agrees_with_shift_plane_and_plane_intersects_points():
    # Cross-check against common.py's plane helpers: shifting the plane
    # inward by exactly the min signed distance should put at least one
    # point exactly on the shifted plane (intersecting), and shifting a
    # little further should report a penetration.
    points = np.zeros((1, 4, 3))
    points[0, :, 2] = [0.2, 0.8, 0.05, 0.5]
    mask = np.ones(4, dtype=bool)
    point = np.array([0.0, 0.0, 0.0])
    normal = np.array([0.0, 0.0, 1.0])

    min_dist = rtbi.min_signed_distance_series(points, mask, point, normal)[0]
    assert np.isclose(min_dist, 0.05, atol=1e-9)

    # shift_plane returns only the moved point; the normal direction is unchanged.
    shifted_point = common.shift_plane(point, normal, min_dist)
    assert common.plane_intersects_points(shifted_point, normal, points[0], mask, tolerance=1e-9)

    shifted_point_past = common.shift_plane(point, normal, min_dist + 0.01)
    assert common.plane_intersects_points(shifted_point_past, normal, points[0], mask, tolerance=0.0)


# ---------------------------------------------------------------------------
# New tests for the box-rescale condition family (box_scaled_0.75x /
# box_scaled_1.25x), added alongside the bugfix to build_modified_batch and
# the render-metadata-override mechanism. See run_test_boundary_intervention.py
# module docstring for the two bugs these changes address.
# ---------------------------------------------------------------------------

def _fake_box_planes():
    # A standard 1x1x1 box centered at x=y=0: x/y in [-0.5, 0.5], z in [0, 1].
    return [
        {"name": "floor", "point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
        {"name": "x_min", "point": [-0.5, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
        {"name": "x_max", "point": [0.5, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]},
        {"name": "y_min", "point": [0.0, -0.5, 0.0], "normal": [0.0, 1.0, 0.0]},
        {"name": "y_max", "point": [0.0, 0.5, 0.0], "normal": [0.0, -1.0, 0.0]},
        {"name": "z_max", "point": [0.0, 0.0, 1.0], "normal": [0.0, 0.0, -1.0]},
    ]


def _with_fake_box_environment_source(fn):
    """Run fn() with common.environment_source monkeypatched to a fixed,
    standard 1x1x1 box manifest. Manual try/finally (no pytest fixture) so
    this also runs under tests/_run_without_pytest.py."""
    planes = _fake_box_planes()

    def fake_environment_source(uid, environment, split="test"):
        assert uid == "fake_uid"
        assert environment == "box"
        return {"boundary_planes": planes}

    original = common.environment_source
    common.environment_source = fake_environment_source
    try:
        return fn()
    finally:
        common.environment_source = original


def test_box_rescale_conditions_names_and_scales():
    conditions = rtbi.box_rescale_conditions()
    assert conditions == [("box_scaled_0.75x", 0.75), ("box_scaled_1.25x", 1.25)]


def test_box_rescale_conditions_respects_custom_factors():
    conditions = rtbi.box_rescale_conditions(scale_factors=(0.5, 2.0))
    names = [name for name, _ in conditions]
    assert names == ["box_scaled_0.5x", "box_scaled_2x"]


def test_rescaled_wall_points_shrinks_symmetrically_about_center():
    def run():
        points = rtbi.rescaled_wall_points("fake_uid", "box", 0.75)
        # Box is already centered at x=y=0, so 0.75x shrink keeps the center
        # fixed and scales each wall's offset from it by 0.75.
        assert np.allclose(points["x_min"], [-0.375, 0.0, 0.0])
        assert np.allclose(points["x_max"], [0.375, 0.0, 0.0])
        assert np.allclose(points["y_min"], [0.0, -0.375, 0.0])
        assert np.allclose(points["y_max"], [0.0, 0.375, 0.0])

    _with_fake_box_environment_source(run)


def test_rescaled_wall_points_grows_symmetrically_about_center():
    def run():
        points = rtbi.rescaled_wall_points("fake_uid", "box", 1.25)
        assert np.allclose(points["x_min"], [-0.625, 0.0, 0.0])
        assert np.allclose(points["x_max"], [0.625, 0.0, 0.0])
        assert np.allclose(points["y_min"], [0.0, -0.625, 0.0])
        assert np.allclose(points["y_max"], [0.0, 0.625, 0.0])

    _with_fake_box_environment_source(run)


def test_rescaled_wall_points_scale_one_is_identity():
    def run():
        points = rtbi.rescaled_wall_points("fake_uid", "box", 1.0)
        assert np.allclose(points["x_min"], [-0.5, 0.0, 0.0])
        assert np.allclose(points["x_max"], [0.5, 0.0, 0.0])
        assert np.allclose(points["y_min"], [0.0, -0.5, 0.0])
        assert np.allclose(points["y_max"], [0.0, 0.5, 0.0])

    _with_fake_box_environment_source(run)


def test_rescaled_wall_points_handles_off_center_box():
    # Box not centered at the origin: x in [1.0, 3.0] (center 2.0),
    # y in [-4.0, 0.0] (center -2.0). Rescaling must pivot about that
    # center, not about the world origin.
    planes = [
        {"name": "floor", "point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
        {"name": "x_min", "point": [1.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
        {"name": "x_max", "point": [3.0, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]},
        {"name": "y_min", "point": [0.0, -4.0, 0.0], "normal": [0.0, 1.0, 0.0]},
        {"name": "y_max", "point": [0.0, 0.0, 0.0], "normal": [0.0, -1.0, 0.0]},
    ]

    def fake_environment_source(uid, environment, split="test"):
        return {"boundary_planes": planes}

    original = common.environment_source
    common.environment_source = fake_environment_source
    try:
        points = rtbi.rescaled_wall_points("fake_uid", "box", 2.0)
        # center_x = 2.0, half-width 1.0 -> doubles to 2.0 -> [0.0, 4.0]
        assert np.isclose(points["x_min"][0], 0.0)
        assert np.isclose(points["x_max"][0], 4.0)
        # center_y = -2.0, half-width 2.0 -> doubles to 4.0 -> [-6.0, 2.0]
        assert np.isclose(points["y_min"][1], -6.0)
        assert np.isclose(points["y_max"][1], 2.0)
    finally:
        common.environment_source = original


def _base_metadata():
    return {
        "coordinate_system": {
            "normalization_cube_bounds_m": {
                "lower": [-0.5, -0.5, 0.0],
                "upper": [0.5, 0.5, 1.0],
            },
        }
    }


def test_patched_metadata_for_single_wall_x_min_updates_lower_x_only():
    base = _base_metadata()
    patched = rtbi.patched_metadata_for_single_wall(base, "x_min", np.array([-0.75, 0.0, 0.0]))
    bounds = patched["coordinate_system"]["normalization_cube_bounds_m"]
    assert bounds["lower"] == [-0.75, -0.5, 0.0]
    assert bounds["upper"] == [0.5, 0.5, 1.0]
    # original metadata dict must not be mutated (deep copy)
    assert base["coordinate_system"]["normalization_cube_bounds_m"]["lower"] == [-0.5, -0.5, 0.0]


def test_patched_metadata_for_single_wall_x_max_updates_upper_x_only():
    base = _base_metadata()
    patched = rtbi.patched_metadata_for_single_wall(base, "x_max", np.array([0.75, 0.0, 0.0]))
    bounds = patched["coordinate_system"]["normalization_cube_bounds_m"]
    assert bounds["upper"] == [0.75, 0.5, 1.0]
    assert bounds["lower"] == [-0.5, -0.5, 0.0]


def test_patched_metadata_for_single_wall_y_min_and_y_max():
    base = _base_metadata()
    patched_min = rtbi.patched_metadata_for_single_wall(base, "y_min", np.array([0.0, -0.9, 0.0]))
    assert patched_min["coordinate_system"]["normalization_cube_bounds_m"]["lower"] == [-0.5, -0.9, 0.0]
    patched_max = rtbi.patched_metadata_for_single_wall(base, "y_max", np.array([0.0, 0.9, 0.0]))
    assert patched_max["coordinate_system"]["normalization_cube_bounds_m"]["upper"] == [0.5, 0.9, 1.0]


def test_patched_metadata_for_single_wall_floor_sets_floor_z_and_lower_z():
    base = _base_metadata()
    patched = rtbi.patched_metadata_for_single_wall(base, "floor", np.array([0.0, 0.0, -0.3]))
    assert patched["coordinate_system"]["floor_z_m"] == -0.3
    assert patched["coordinate_system"]["normalization_cube_bounds_m"]["lower"][2] == -0.3
    # x/y bounds untouched by a floor move
    assert patched["coordinate_system"]["normalization_cube_bounds_m"]["lower"][:2] == [-0.5, -0.5]


def test_patched_metadata_for_single_wall_missing_bounds_is_noop_but_no_crash():
    base = {"coordinate_system": {}}
    patched = rtbi.patched_metadata_for_single_wall(base, "x_min", np.array([-0.75, 0.0, 0.0]))
    assert "normalization_cube_bounds_m" not in patched["coordinate_system"]


def test_patched_metadata_for_box_rescale_updates_all_four_walls():
    base = _base_metadata()
    wall_points = {
        "x_min": np.array([-0.375, 0.0, 0.0]),
        "x_max": np.array([0.375, 0.0, 0.0]),
        "y_min": np.array([0.0, -0.375, 0.0]),
        "y_max": np.array([0.0, 0.375, 0.0]),
    }
    patched = rtbi.patched_metadata_for_box_rescale(base, wall_points)
    bounds = patched["coordinate_system"]["normalization_cube_bounds_m"]
    assert bounds["lower"] == [-0.375, -0.375, 0.0]
    assert bounds["upper"] == [0.375, 0.375, 1.0]
    # floor/ceiling (z) bounds must be untouched by a box-rescale patch
    assert bounds["lower"][2] == 0.0
    assert bounds["upper"][2] == 1.0
    # original metadata dict must not be mutated (deep copy)
    assert base["coordinate_system"]["normalization_cube_bounds_m"]["lower"] == [-0.5, -0.5, 0.0]


def test_patched_metadata_for_box_rescale_missing_bounds_is_noop_but_no_crash():
    base = {"coordinate_system": {}}
    wall_points = {
        "x_min": np.array([-0.375, 0.0, 0.0]),
        "x_max": np.array([0.375, 0.0, 0.0]),
        "y_min": np.array([0.0, -0.375, 0.0]),
        "y_max": np.array([0.0, 0.375, 0.0]),
    }
    patched = rtbi.patched_metadata_for_box_rescale(base, wall_points)
    assert "normalization_cube_bounds_m" not in patched["coordinate_system"]


def test_build_modified_batch_bugfix_returns_shifted_point_not_original():
    # Regression test for Bug #1 (see module docstring / README): the
    # function must return the SHIFTED point, not the original un-shifted
    # point, since run_condition()'s metrics are computed against whatever
    # point this function returns. This is a torch-dependent function, so
    # this test only runs when torch is importable; it is skipped (not
    # failed) in the torch-free sandbox.
    try:
        import torch
    except ImportError:
        return  # torch-free sandbox: cannot exercise this function, skip.

    batch = {
        "boundary_point": torch.zeros(1, 1, 3),
        "boundary_normal": torch.tensor([[[0.0, 0.0, 1.0]]]),
    }
    modified, moved_point, normal_unit = rtbi.build_modified_batch(batch, plane_idx=0, delta=0.3)
    assert torch.allclose(moved_point, torch.tensor([0.0, 0.0, 0.3]))
    assert torch.allclose(modified["boundary_point"][0, 0], torch.tensor([0.0, 0.0, 0.3]))
    # the bug returned the pre-shift point instead:
    assert not torch.allclose(moved_point, torch.zeros(3))
