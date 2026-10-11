import torch

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.impulse_recurrence_diffusion_v1.core import (
    CHANNELS,
    INITIAL_LINEAR,
    LINEAR_IMPULSE,
    WrenchDenoiser,
    closest_lever_arm,
    decode_wrench_recurrence,
)


def test_recurrence_integrates_initial_velocity_without_contact():
    frames = 4
    token = torch.zeros(2, frames, CHANNELS)
    token[..., INITIAL_LINEAR] = torch.tensor([0.1, -0.2, 0.3])
    observed_com = torch.zeros(2, 3)
    observed_rotation = torch.eye(3).repeat(2, 1, 1)
    radius = torch.tensor([2.0, 1.0])
    normals = torch.eye(3)[:2].repeat(2, 3, 1)
    active = torch.zeros(2, frames, 6)
    com, rotation, velocity, omega = decode_wrench_recurrence(
        token, observed_com, observed_rotation, radius, normals, active,
        torch.zeros(3),
    )
    frame = torch.arange(1, frames + 1).view(1, frames, 1)
    expected = frame * radius[:, None, None] * torch.tensor([0.1, -0.2, 0.3])
    torch.testing.assert_close(com, expected)
    torch.testing.assert_close(velocity, token[..., INITIAL_LINEAR])
    torch.testing.assert_close(rotation, observed_rotation[:, None].expand_as(rotation))
    torch.testing.assert_close(omega, torch.zeros_like(omega))


def test_closest_lever_arm_has_plane_axis():
    com = torch.zeros(2, 4, 3)
    rotation = torch.eye(3).repeat(2, 4, 1, 1)
    reference = torch.randn(2, 7, 3)
    boundary_point = torch.randn(2, 6, 3)
    boundary_normal = torch.randn(2, 6, 3)
    lever = closest_lever_arm(com, rotation, reference, boundary_point, boundary_normal)
    assert lever.shape == (2, 4, 6, 3)


def test_coupled_recurrence_turns_contact_force_into_torque():
    token = torch.zeros(1, 2, CHANNELS)
    impulse = token[..., LINEAR_IMPULSE].reshape(1, 2, 6, 3)
    impulse[:, 1, 0, 1] = 1.0
    active = torch.zeros(1, 2, 6)
    active[:, 1, 0] = 1
    normal = torch.tensor([[[0.0, 0.0, 1.0]]]).expand(1, 6, 3)
    reference = torch.tensor([[[1.0, 0.0, 0.0]]])
    _, _, _, omega = decode_wrench_recurrence(
        token, torch.zeros(1, 3), torch.eye(3)[None], torch.ones(1), normal,
        active, torch.zeros(3), True, reference, torch.zeros(1, 6, 3), True,
    )
    torch.testing.assert_close(omega[0, 1], torch.tensor([0.0, 0.0, 1.0]))


def test_wrench_denoiser_output_shape():
    batch, frames, condition_dim = 2, 5, 8
    _, abar = cosine_schedule(3, torch.device("cpu"))
    model = WrenchDenoiser(
        condition_dim, frames, abar, torch.zeros(1, 1, CHANNELS),
        torch.ones(1, 1, CHANNELS), width=32, blocks=1,
        refinement_blocks=1, contact_mode="oracle",
    )
    noisy = torch.randn(batch, frames, CHANNELS)
    geometry = {
        "observed_com": torch.zeros(batch, 3),
        "observed_rotation": torch.eye(3).repeat(batch, 1, 1),
        "radius": torch.ones(batch),
        "reference": torch.randn(batch, 7, 3),
        "boundary_point": torch.randn(batch, 6, 3),
        "boundary_normal": torch.randn(batch, 6, 3),
        "boundary_mask": torch.ones(batch, 6, dtype=torch.bool),
        "gravity": torch.tensor([0.0, 0.0, -0.01]),
    }
    output = model(
        noisy, torch.tensor([0, 2]), torch.randn(batch, condition_dim), geometry,
        torch.zeros(batch, frames, 6, dtype=torch.bool),
    )
    assert output.shape == noisy.shape
