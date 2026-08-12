import torch

from dino_mechanics_memory.floor_boundary_graph import (
    GenericBoundaryGraph, floor_as_boundary,
)


def _scene():
    physical = torch.randn(1, 3, 5, 8)
    position = torch.randn(1, 3, 5, 3)
    mask = torch.ones(1, 5, dtype=torch.bool)
    radius = torch.ones(1)
    point = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]])
    normal = torch.tensor([[[0., 0., 1.], [-1., 0., 0.]]])
    velocity = torch.zeros(1, 2, 3)
    valid = torch.ones(1, 2, dtype=torch.bool)
    return physical, position, mask, radius, point, normal, velocity, valid


def test_legacy_floor_adapter():
    values = floor_as_boundary(torch.tensor([0.3, -0.2]))
    assert values["boundary_point"].shape == (2, 1, 3)
    assert torch.allclose(values["boundary_point"][:, 0, 2], torch.tensor([0.3, -0.2]))
    assert torch.allclose(values["boundary_normal"][..., 2], torch.ones(2, 1))


def test_boundary_graph_accepts_multiple_planes_and_padding():
    graph = GenericBoundaryGraph(8, 4, top_k=2)
    values = list(_scene())
    values[-1][:, 1] = False
    output = graph(*values)
    assert output.point_message.shape == (1, 3, 5, 4)
    assert output.global_message.shape == (1, 3, 4)
    assert torch.isfinite(output.point_message).all()


def test_boundary_permutation_does_not_change_messages():
    graph = GenericBoundaryGraph(8, 4, top_k=2)
    values = _scene()
    first = graph(*values).point_message
    order = torch.tensor([1, 0])
    permuted = graph(
        *values[:4], values[4][:, order], values[5][:, order],
        values[6][:, order], values[7][:, order],
    ).point_message
    assert torch.allclose(first, permuted, atol=1e-6)
