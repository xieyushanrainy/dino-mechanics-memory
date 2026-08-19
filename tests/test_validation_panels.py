import torch

from dino_mechanics_memory.validation_panels import classify_boundary_panel


def _box(point):
    target = torch.tensor(point, dtype=torch.float32).reshape(1, 1, 1, 3)
    boundary_point = torch.tensor([[
        [0., 0., 0.], [-.5, 0., 0.], [.5, 0., 0.],
        [0., -.5, 0.], [0., .5, 0.], [0., 0., 1.],
    ]])
    boundary_normal = torch.tensor([[
        [0., 0., 1.], [1., 0., 0.], [-1., 0., 0.],
        [0., 1., 0.], [0., -1., 0.], [0., 0., -1.],
    ]])
    return classify_boundary_panel(
        "box", target, torch.ones(1, 1, 1, dtype=torch.bool), torch.ones(1),
        boundary_point, boundary_normal, torch.ones(1, 6, dtype=torch.bool),
    )


def test_five_validation_panels():
    assert _box([0., 0., .5]) == "box_no_contact"
    assert _box([0., 0., .01]) == "box_single_plane"
    assert _box([-.49, 0., .01]) == "box_edge_two_plane"
    assert _box([-.49, -.49, .01]) == "box_corner_three_plane"
    assert classify_boundary_panel(
        "floor", torch.zeros(1, 1, 1, 3), torch.ones(1, 1, 1, dtype=torch.bool),
        torch.ones(1), torch.zeros(1, 1, 3), torch.tensor([[[0., 0., 1.]]]),
        torch.ones(1, 1, dtype=torch.bool),
    ) == "floor_only"
