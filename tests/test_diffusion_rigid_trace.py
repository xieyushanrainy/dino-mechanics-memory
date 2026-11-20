import torch

from experiments.diffusion_rigid_trace_v1.core import (
    decode_increments, encode_increments, so3_exp, so3_log,
)


def test_so3_log_exp_row_vector_roundtrip():
    torch.manual_seed(2)
    vector = torch.randn(24, 3) * 0.4
    rebuilt = so3_exp(so3_log(so3_exp(vector)))
    torch.testing.assert_close(rebuilt, so3_exp(vector), atol=2e-6, rtol=2e-6)


def test_se3_increment_roundtrip():
    torch.manual_seed(3)
    batch, frames = 3, 11
    observed_r = so3_exp(torch.randn(batch, 3) * 0.2)
    observed_c = torch.randn(batch, 3)
    radius = torch.rand(batch) + 0.5
    tokens = torch.randn(batch, frames, 6) * 0.05
    com, rotation = decode_increments(tokens, observed_r, observed_c, radius, True)
    rebuilt = encode_increments(observed_r, rotation, observed_c, com, radius, True)
    torch.testing.assert_close(rebuilt, tokens, atol=3e-6, rtol=3e-6)


def test_contact_pivot_is_representable_by_com_plus_rotation():
    point = torch.tensor([0.4, -0.2, 0.0])
    pivot = torch.tensor([0.0, 0.0, 0.0])
    delta = so3_exp(torch.tensor([[0.0, 0.0, 0.3]]))
    next_point = pivot + (point - pivot) @ delta[0]
    tokens = torch.cat((next_point - point, torch.tensor([0.0, 0.0, 0.3])), -1)[None, None]
    com, rotation = decode_increments(tokens, torch.eye(3)[None], point[None],
                                      torch.ones(1), True)
    torch.testing.assert_close(com[:, 0], next_point[None])
    torch.testing.assert_close(rotation[:, 0], delta)
