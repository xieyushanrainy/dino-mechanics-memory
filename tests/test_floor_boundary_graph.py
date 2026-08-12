import torch

from dino_mechanics_memory.floor_boundary_graph import (
    BoundaryConditionedMotion, FloorBoundaryGraph,
)
from dino_mechanics_memory.rotation_kabsch import PointwiseKabschRotation


def _values():
    physical = torch.randn(1, 3, 5, 8)
    reference = torch.randn(1, 5, 3)
    reference -= reference.mean(1, keepdim=True)
    position = reference[:, None].expand(-1, 3, -1, -1).clone()
    mask = torch.ones(1, 5, dtype=torch.bool)
    return physical, reference, position, mask


def test_floor_graph_builds_stronger_edges_near_the_plane():
    physical, reference, position, mask = _values()
    position[..., 2] = torch.tensor([1.0, 0.2, 0.0])[None, :, None]
    graph = FloorBoundaryGraph(8, 4, floor_dim=3)
    output = graph(
        physical, position, reference, mask, torch.ones(1), torch.zeros(1),
    )
    assert output.point_message.shape == (1, 3, 5, 4)
    assert output.global_message.shape == (1, 3, 4)
    assert output.edge_weight[:, 2].mean() > output.edge_weight[:, 0].mean()


def test_matched_arms_have_identical_initial_predictions():
    physical, reference, _, mask = _values()
    old = PointwiseKabschRotation(8, 16)
    control = BoundaryConditionedMotion(8, 4, 16, use_boundary=False)
    boundary = BoundaryConditionedMotion(8, 4, 16, use_boundary=True)
    control.initialize_rotation(old)
    boundary.load_state_dict(control.state_dict())
    base_com = torch.randn(1, 3, 3)
    provisional_rotation = torch.eye(3).expand(1, 3, 3, 3).clone()
    args = (
        base_com, physical, provisional_rotation, reference,
        torch.randn(1, 5, 3), torch.randn(1, 3, 5),
        mask, torch.ones(1), torch.zeros(1),
    )
    left = control(*args)[:2]
    right = boundary(*args)[:2]
    for control_value, boundary_value in zip(left, right):
        assert torch.allclose(control_value, boundary_value, atol=1e-6)
