import torch

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.net_wrench_diffusion_v1.core import (
    CHANNELS, INITIAL_LINEAR, NET_ANGULAR, NET_LINEAR, NetWrenchDenoiser,
    decode_net_wrench,
)


def test_net_wrench_is_the_only_motion_source():
    token = torch.zeros(1, 3, CHANNELS)
    token[..., INITIAL_LINEAR] = torch.tensor([0.1, 0.0, 0.0])
    token[:, 1:, NET_LINEAR] = torch.tensor([0.0, 0.1, 0.0])
    token[:, 1:, NET_ANGULAR] = torch.tensor([0.0, 0.0, 0.1])
    com, _, velocity, omega = decode_net_wrench(
        token, torch.zeros(1, 3), torch.eye(3)[None], torch.ones(1), torch.zeros(3)
    )
    torch.testing.assert_close(velocity[0, :, 1], torch.tensor([0.0, 0.1, 0.2]))
    torch.testing.assert_close(omega[0, :, 2], torch.tensor([0.0, 0.1, 0.2]))
    torch.testing.assert_close(com[0, :, 0], torch.tensor([0.1, 0.2, 0.3]))


def test_net_wrench_denoiser_shape_for_both_prediction_types():
    batch, frames, condition_dim = 2, 5, 8
    _, abar = cosine_schedule(3, torch.device("cpu"))
    geometry = {
        "observed_com": torch.zeros(batch, 3),
        "observed_rotation": torch.eye(3).repeat(batch, 1, 1),
        "radius": torch.ones(batch), "reference": torch.randn(batch, 7, 3),
        "boundary_point": torch.randn(batch, 6, 3),
        "boundary_normal": torch.randn(batch, 6, 3),
        "boundary_mask": torch.ones(batch, 6, dtype=torch.bool),
        "gravity": torch.tensor([0.0, 0.0, -0.01]),
    }
    noisy = torch.randn(batch, frames, CHANNELS)
    for prediction_type in ("epsilon", "x0"):
        model = NetWrenchDenoiser(
            condition_dim, frames, abar, torch.zeros(1, 1, CHANNELS),
            torch.ones(1, 1, CHANNELS), width=32, blocks=1,
            refinement_blocks=1, prediction_type=prediction_type,
        )
        output = model(
            noisy, torch.tensor([0, 2]), torch.randn(batch, condition_dim), geometry,
            torch.zeros(batch, frames, 6, dtype=torch.bool),
        )
        assert output.shape == noisy.shape
