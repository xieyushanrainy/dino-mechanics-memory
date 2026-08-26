import torch

from dino_mechanics_memory.losses import (
    causal_com_floor_multibounce_envelope,
    causal_visual_deformation_loss,
    multi_bounce_envelope_phase_clock,
)


def inputs():
    frames, points = 9, 3
    heights = torch.tensor([1.0, 0.5, 0.0, 0.5, 0.2, 0.4, 0.3, 0.35, 0.34])
    com = torch.zeros(1, frames, 3)
    com[0, :, 2] = heights
    mask = torch.ones(1, points, dtype=torch.bool)
    indices = torch.tensor([[[1], [2], [0]]])
    neighbours = torch.ones_like(indices, dtype=torch.bool)
    reference = torch.tensor([[[-1.0, 0, -1.0], [0.0, 0, 1.0], [1.0, 0, -1.0]]])
    rotation = torch.eye(3)[None, None].expand(1, frames, 3, 3)
    return com, mask, indices, neighbours, reference, rotation


def v4_loss(predicted, com, mask, indices, neighbours, reference, rotation):
    return causal_visual_deformation_loss(
        predicted, com, mask, torch.ones(1), torch.zeros(1), indices,
        neighbours, reference_shape=reference, rotation=rotation,
    )


def test_multibounce_envelope_scales_later_impacts_by_apex_drop():
    com, *_ = inputs()
    envelope, peak, count, secondary = causal_com_floor_multibounce_envelope(
        com, torch.ones(1), torch.zeros(1),
    )
    assert peak.item() == 2
    assert count.item() == 3
    assert torch.allclose(envelope[0, [2, 4, 6]], torch.tensor([1.0, 0.3, 0.1]))
    assert abs(secondary.item() - 0.2) < 1e-6


def test_multibounce_phase_clock_resets_at_every_contact():
    com, *_ = inputs()
    envelope, _, _, _ = causal_com_floor_multibounce_envelope(
        com, torch.ones(1), torch.zeros(1),
    )
    phase = multi_bounce_envelope_phase_clock(envelope)
    assert torch.allclose(phase[0, [2, 4, 6]], torch.tensor([0.0, -0.7, -0.9]))


def test_v4_zero_deformation_is_penalized():
    com, mask, indices, neighbours, reference, rotation = inputs()
    result = v4_loss(
        torch.zeros(1, 9, 3, 3), com, mask, indices, neighbours,
        reference, rotation,
    )
    assert result.envelope.item() > 0
    assert result.total.item() > 0


def test_v4_prefers_inward_compression_and_outward_restoration():
    com, mask, indices, neighbours, reference, rotation = inputs()
    envelope, _, _, _ = causal_com_floor_multibounce_envelope(
        com, torch.ones(1), torch.zeros(1),
    )
    radial = torch.nn.functional.normalize(reference, dim=-1)
    inward = -radial[:, None] * envelope[..., None, None] * 0.05
    outward = -inward
    good = v4_loss(inward, com, mask, indices, neighbours, reference, rotation)
    bad = v4_loss(outward, com, mask, indices, neighbours, reference, rotation)
    assert good.compression.item() < bad.compression.item()
    assert good.restoration.item() < bad.restoration.item()


def test_v4_penalizes_expansion_beyond_rest_shape():
    com, mask, indices, neighbours, reference, rotation = inputs()
    expanded = reference[:, None].expand(-1, 9, -1, -1) * 0.10
    result = v4_loss(
        expanded, com, mask, indices, neighbours, reference, rotation,
    )
    assert result.strain_cap.item() > 0


def test_v4_top_constraint_penalizes_only_downward_top_motion():
    com, mask, indices, neighbours, reference, rotation = inputs()
    envelope, _, _, _ = causal_com_floor_multibounce_envelope(
        com, torch.ones(1), torch.zeros(1),
    )
    stable = torch.zeros(1, 9, 3, 3)
    stable[0, :, (0, 2), 2] = envelope[0, :, None] * 0.05 * 0.2
    downward = stable.clone()
    downward[0, :, 1, 2] = -envelope[0] * 0.05 * 0.1
    good = v4_loss(stable, com, mask, indices, neighbours, reference, rotation)
    bad = v4_loss(downward, com, mask, indices, neighbours, reference, rotation)
    assert good.top_no_down.item() < bad.top_no_down.item()
