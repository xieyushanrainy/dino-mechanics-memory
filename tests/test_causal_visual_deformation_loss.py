import torch

from dino_mechanics_memory.losses import causal_visual_deformation_loss


def inputs():
    frames, points = 5, 3
    com = torch.zeros(1, frames, 3)
    com[0, :, 2] = torch.tensor([0.20, 0.08, 0.02, 0.08, 0.20])
    position = torch.zeros(1, frames, points, 3)
    position[..., 2] = com[:, :, None, 2] - 0.02
    mask = torch.ones(1, points, dtype=torch.bool)
    indices = torch.tensor([[[1], [2], [0]]])
    neighbours = torch.ones_like(indices, dtype=torch.bool)
    return com, position, mask, indices, neighbours


def test_causal_envelope_prefers_peak_at_lowest_com():
    com, position, mask, indices, neighbours = inputs()
    deformation = torch.zeros(1, 5, 3, 3)
    # Zero-centred spatial mode with 5% radius RMS at the causal peak.
    mode = torch.tensor([[-1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
    mode = mode / torch.sqrt(mode.square().sum(-1).mean())
    envelope = torch.tensor([0.0, 2 / 3, 1.0, 2 / 3, 0.0])
    deformation[0] = envelope[:, None, None] * 0.05 * mode[None]
    result = causal_visual_deformation_loss(
        deformation, com, mask, torch.ones(1), torch.zeros(1),
        indices, neighbours,
    )
    assert result.peak_timing_error.item() == 0
    assert abs(result.peak_magnitude.item() - 0.05) < 1e-5
    assert result.envelope_correlation.item() > 0.9


def test_zero_deformation_is_penalized_during_causal_compression():
    com, position, mask, indices, neighbours = inputs()
    result = causal_visual_deformation_loss(
        torch.zeros(1, 5, 3, 3), com, mask, torch.ones(1),
        torch.zeros(1), indices, neighbours,
    )
    assert result.envelope.item() > 0
    assert result.total.item() > 0
