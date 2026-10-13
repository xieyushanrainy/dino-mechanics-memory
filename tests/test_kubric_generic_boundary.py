import numpy as np
import torch

from experiments.kubric_generic_boundary_v1.audit_dataset import surface_gap
from experiments.kubric_generic_boundary_v1.build_cache import (
    plane_token,
    scene_point_cloud,
)
from experiments.kubric_generic_boundary_v1.model import (
    ColliderSetEncoder,
    MultiObjectPointCloudEncoder,
    TemporalMultiObjectPointCloudEncoder,
    initialize_temporal_from_shared,
    initialize_contact_timing_from_shared,
    initialize_tangential_from_shared,
    initialize_rest_masked_from_shared,
    initialize_protected_from_shared,
    initialize_from_shared,
)
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser


def test_surface_gap_is_symmetric_and_uses_nearest_points():
    left = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    right = np.array([[1.0, 0.0, 0.0], [8.0, 0.0, 0.0], [9.0, 0.0, 0.0]])

    assert surface_gap(left, right) == 1.0
    assert surface_gap(right, left) == 1.0


def test_scene_point_cloud_contains_all_objects_and_marks_target():
    object_id = np.array([0, 0, 1, 1])
    local = np.array([
        [-0.5, 0, 0], [0.5, 0, 0], [-0.5, 0, 0], [0.5, 0, 0],
    ], np.float32)
    world = np.stack((local, local + np.array([0, 0, 1], np.float32)))
    points, point_mask, object_mask = scene_point_cloud(
        world, local, object_id, target=1, predict_from=2,
        target_radius=1.0, points_per_object=4,
    )
    assert points.shape == (10, 4, 10)
    assert object_mask.tolist() == [True, True] + [False] * 8
    assert point_mask[:2].all()
    assert np.all(points[0, :, -1] == 0)
    assert np.all(points[1, :, -1] == 1)


def test_axis_aligned_box_is_six_compatible_plane_tokens():
    centres = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], np.float32)
    points = np.array([
        [[-0.2, 0, 0], [0.2, 0, 0]],
        [[-0.1, 0, 0], [0.3, 0, 0]],
    ], np.float32)
    planes = []
    for axis in range(3):
        for side in (-1.0, 1.0):
            point = np.zeros(3, np.float32); point[axis] = 2 * side
            normal = np.zeros(3, np.float32); normal[axis] = -side
            planes.append(plane_token(centres, points, 1.0, point, normal))
    tokens = np.stack(planes)
    assert tokens.shape == (6, 14)
    assert np.all(tokens[:, :2] == np.array([1.0, 0.0]))
    assert np.all(tokens[:, -2] > 0)  # target cloud is inside every half-space


def test_set_encoders_are_permutation_invariant():
    torch.manual_seed(4)
    condition = torch.randn(2, 7)
    collider = ColliderSetEncoder(14, 7).eval()
    token = torch.randn(2, 5, 14)
    mask = torch.ones(2, 5, dtype=torch.bool)
    order = torch.tensor([3, 0, 4, 1, 2])
    assert torch.allclose(
        collider(token, mask, condition),
        collider(token[:, order], mask[:, order], condition), atol=1e-6,
    )

    scene = MultiObjectPointCloudEncoder(10, 7).eval()
    points = torch.randn(2, 4, 6, 10)
    point_mask = torch.ones(2, 4, 6, dtype=torch.bool)
    object_mask = torch.ones(2, 4, dtype=torch.bool)
    object_order = torch.tensor([2, 0, 3, 1])
    point_order = torch.tensor([4, 0, 5, 2, 1, 3])
    expected = scene(points, point_mask, object_mask, condition)
    actual = scene(
        points[:, object_order][:, :, point_order],
        point_mask[:, object_order][:, :, point_order],
        object_mask[:, object_order], condition,
    )
    assert torch.allclose(expected, actual, atol=1e-6)


def test_zero_connected_warm_start_exactly_matches_shared_model():
    torch.manual_seed(9)
    shared = TemporalDenoiser(6, 13, 16).eval()
    generic = initialize_from_shared(
        {"model": shared.state_dict()}, 13, 16, torch.device("cpu"),
    ).eval()
    noisy = torch.randn(3, 16, 6)
    step = torch.tensor([0, 7, 29])
    condition = torch.randn(3, 13)
    collider = torch.randn(3, 5, 14)
    collider_mask = torch.ones(3, 5, dtype=torch.bool)
    points = torch.randn(3, 4, 8, 10)
    point_mask = torch.ones(3, 4, 8, dtype=torch.bool)
    object_mask = torch.ones(3, 4, dtype=torch.bool)
    with torch.no_grad():
        expected = shared(noisy, step, condition)
        actual = generic(
            noisy, step, condition, collider, collider_mask,
            points, point_mask, object_mask,
        )
    assert torch.equal(expected, actual)


def test_protected_residual_warm_start_exactly_matches_shared_model():
    torch.manual_seed(12)
    shared = TemporalDenoiser(6, 13, 16).eval()
    protected = initialize_protected_from_shared(
        {"model": shared.state_dict()}, 13, 16, torch.device("cpu"),
    ).eval()
    noisy = torch.randn(2, 16, 6)
    step = torch.tensor([3, 19])
    condition = torch.randn(2, 13)
    collider = torch.randn(2, 5, 14)
    collider_mask = torch.ones(2, 5, dtype=torch.bool)
    points = torch.randn(2, 4, 8, 10)
    point_mask = torch.ones(2, 4, 8, dtype=torch.bool)
    object_mask = torch.ones(2, 4, dtype=torch.bool)
    with torch.no_grad():
        expected = shared(noisy, step, condition)
        actual = protected(
            noisy, step, condition, collider, collider_mask,
            points, point_mask, object_mask,
        )
    assert torch.equal(expected, actual)
    assert all(not parameter.requires_grad for parameter in protected.base.parameters())


def test_temporal_scene_encoder_is_point_and_object_permutation_invariant():
    torch.manual_seed(22)
    encoder = TemporalMultiObjectPointCloudEncoder(10, 7, 16).eval()
    points = torch.randn(2, 4, 6, 10)
    points[..., 9] = 0
    points[:, 1, :, 9] = 1
    point_mask = torch.ones(2, 4, 6, dtype=torch.bool)
    object_mask = torch.ones(2, 4, dtype=torch.bool)
    condition = torch.randn(2, 7)
    object_order = torch.tensor([2, 0, 3, 1])
    point_order = torch.tensor([4, 0, 5, 2, 1, 3])
    with torch.no_grad():
        expected = encoder(points, point_mask, object_mask, condition)
        actual = encoder(
            points[:, object_order][:, :, point_order],
            point_mask[:, object_order][:, :, point_order],
            object_mask[:, object_order], condition,
        )
    assert torch.allclose(expected, actual, atol=1e-6)


def test_protected_temporal_warm_start_exactly_matches_shared_model():
    torch.manual_seed(23)
    shared = TemporalDenoiser(6, 13, 16).eval()
    model = initialize_temporal_from_shared(
        {"model": shared.state_dict()}, 13, 16, torch.device("cpu"),
    ).eval()
    noisy = torch.randn(2, 16, 6); step = torch.tensor([4, 21])
    condition = torch.randn(2, 13)
    collider = torch.randn(2, 5, 14); collider_mask = torch.ones(2, 5, dtype=torch.bool)
    points = torch.randn(2, 4, 8, 10); points[..., 9] = 0; points[:, 0, :, 9] = 1
    point_mask = torch.ones(2, 4, 8, dtype=torch.bool)
    object_mask = torch.ones(2, 4, dtype=torch.bool)
    with torch.no_grad():
        expected = shared(noisy, step, condition)
        actual = model(noisy, step, condition, collider, collider_mask,
                       points, point_mask, object_mask)
    assert torch.equal(expected, actual)


def test_contact_timing_warm_start_and_head_shape():
    torch.manual_seed(24)
    shared = TemporalDenoiser(6, 13, 16).eval()
    model = initialize_contact_timing_from_shared(
        {"model": shared.state_dict()}, 13, 16, torch.device("cpu"),
    ).eval()
    noisy = torch.randn(2, 16, 6); step = torch.tensor([5, 22])
    condition = torch.randn(2, 13)
    collider = torch.randn(2, 5, 14); collider_mask = torch.ones(2, 5, dtype=torch.bool)
    points = torch.randn(2, 4, 8, 10); points[..., 9] = 0; points[:, 0, :, 9] = 1
    point_mask = torch.ones(2, 4, 8, dtype=torch.bool)
    object_mask = torch.ones(2, 4, dtype=torch.bool)
    with torch.no_grad():
        expected = shared(noisy, step, condition)
        actual, gate, contact = model(
            noisy, step, condition, collider, collider_mask, points,
            point_mask, object_mask, return_gate=True,
        )
    assert torch.equal(expected, actual)
    assert gate.shape == (2,)
    assert contact.shape == (2, 16)


def test_tangential_residual_cannot_directly_change_rotation_or_clearance():
    torch.manual_seed(25)
    shared = TemporalDenoiser(6, 13, 16).eval()
    model = initialize_tangential_from_shared(
        {"model": shared.state_dict()}, 13, 16, torch.device("cpu"),
    ).eval()
    # Make the correction nonzero to test its channel mask, not just warm start.
    torch.nn.init.normal_(model.residual.output[-1].weight)
    noisy = torch.randn(2, 16, 6); step = torch.tensor([6, 23])
    condition = torch.randn(2, 13)
    collider = torch.randn(2, 5, 14); collider_mask = torch.ones(2, 5, dtype=torch.bool)
    points = torch.randn(2, 4, 8, 10); points[..., 9] = 0; points[:, 0, :, 9] = 1
    point_mask = torch.ones(2, 4, 8, dtype=torch.bool)
    object_mask = torch.ones(2, 4, dtype=torch.bool)
    with torch.no_grad():
        base = shared(noisy, step, condition)
        actual = model(noisy, step, condition, collider, collider_mask,
                       points, point_mask, object_mask)
    assert torch.equal(base[..., :3], actual[..., :3])
    assert torch.equal(base[..., 5], actual[..., 5])
    assert not torch.equal(base[..., 3:5], actual[..., 3:5])


def test_rest_masked_residual_stops_at_support_onset():
    torch.manual_seed(26)
    shared = TemporalDenoiser(6, 13, 16).eval()
    model = initialize_rest_masked_from_shared(
        {"model": shared.state_dict()}, 13, 16, torch.device("cpu"),
    ).eval()
    torch.nn.init.normal_(model.residual.output[-1].weight)
    noisy = torch.randn(1, 16, 6); step = torch.tensor([7])
    condition = torch.randn(1, 13)
    condition[:, -2] = 1.0
    condition[:, -1] = 8 / 15
    collider = torch.randn(1, 5, 14); collider_mask = torch.ones(1, 5, dtype=torch.bool)
    points = torch.randn(1, 4, 8, 10); points[..., 9] = 0; points[:, 0, :, 9] = 1
    point_mask = torch.ones(1, 4, 8, dtype=torch.bool)
    object_mask = torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        base = shared(noisy, step, condition)
        actual = model(noisy, step, condition, collider, collider_mask,
                       points, point_mask, object_mask)
    assert not torch.equal(base[:, :8, 3:5], actual[:, :8, 3:5])
    assert torch.equal(base[:, 8:, 3:5], actual[:, 8:, 3:5])
