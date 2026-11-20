import torch

from experiments.kubric_clearance_diffusion_v1.core import decode


def test_clearance_decoder_generates_nonnegative_floor_gap():
    token = torch.zeros(2, 4, 6)
    token[..., 5] = torch.tensor([-6.0, 0.0])[:, None]
    observed_com = torch.zeros(2, 3)
    observed_rotation = torch.eye(3).repeat(2, 1, 1)
    radius = torch.ones(2)
    reference = torch.tensor([[[0.0, 0.0, -1.0]]]).repeat(2, 1, 1)
    point = torch.zeros(2, 6, 3)
    normal = torch.zeros(2, 6, 3); normal[:, 0, 2] = 1
    com, _, clearance = decode(
        token, observed_com, observed_rotation, radius, reference, point, normal
    )
    gap = com[..., 2] - 1.0
    torch.testing.assert_close(gap, clearance)
    assert bool((clearance >= 0).all())
