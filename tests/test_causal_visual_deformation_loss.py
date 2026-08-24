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


def test_directional_mvp_prefers_inward_compression_and_outward_restoration():
    com, _, mask, indices, neighbours = inputs()
    reference = torch.tensor([[[-1.0, 0, -1.0], [0.0, 0, -1.0], [1.0, 0, -1.0]]])
    radial = torch.nn.functional.normalize(reference, dim=-1)
    envelope = torch.tensor([0.0, 2 / 3, 1.0, 2 / 3, 0.0])
    inward = -radial[:, None] * envelope[None, :, None, None] * 0.05
    outward = -inward
    rotation = torch.eye(3)[None, None].expand(1, 5, 3, 3)
    good = causal_visual_deformation_loss(
        inward, com, mask, torch.ones(1), torch.zeros(1), indices, neighbours,
        temporal_weight=0.1, spatial_weight=0.1, reference_shape=reference,
        rotation=rotation, directional_mvp=True,
    )
    bad = causal_visual_deformation_loss(
        outward, com, mask, torch.ones(1), torch.zeros(1), indices, neighbours,
        temporal_weight=0.1, spatial_weight=0.1, reference_shape=reference,
        rotation=rotation, directional_mvp=True,
    )
    assert good.compression.item() < bad.compression.item()
    assert good.restoration.item() < bad.restoration.item()
    assert good.total.item() < bad.total.item()


def test_directional_mvp_penalizes_expansion_beyond_rest_shape():
    com, _, mask, indices, neighbours = inputs()
    reference = torch.tensor([[[-1.0, 0, -1.0], [0.0, 0, -1.0], [1.0, 0, -1.0]]])
    rotation = torch.eye(3)[None, None].expand(1, 5, 3, 3)
    expanded = reference[:, None].expand(-1, 5, -1, -1) * 0.10
    result = causal_visual_deformation_loss(
        expanded, com, mask, torch.ones(1), torch.zeros(1), indices, neighbours,
        reference_shape=reference, rotation=rotation, directional_mvp=True,
    )
    assert result.strain_cap.item() > 0
