import torch

from dino_mechanics_memory.losses import (
    causal_com_floor_multibounce_envelope, causal_envelope_phase_clock,
    causal_visual_deformation_loss, multi_bounce_envelope_phase_clock,
    multi_bounce_gt_incremental_guidance_loss,
    phase_aligned_gt_scalar_guidance_loss,
    phase_aware_gt_deformation_guidance_loss,
)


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


def test_causal_phase_clock_uses_ordered_compression_and_restoration_phases():
    envelope = torch.tensor([[0.0, 0.5, 1.0, 0.5, 0.0]])
    phase = causal_envelope_phase_clock(envelope, torch.tensor([2]))
    assert torch.allclose(phase, torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]]))


def test_v2_terminal_zero_is_inactive_without_observed_restoration():
    com, _, mask, indices, neighbours = inputs()
    # Finish at the causal minimum: the envelope is still one at the boundary.
    com[0, :, 2] = torch.tensor([0.20, 0.15, 0.10, 0.05, 0.02])
    reference = torch.tensor([[[-1.0, 0, -1.0], [0.0, 0, -1.0], [1.0, 0, -1.0]]])
    rotation = torch.eye(3)[None, None].expand(1, 5, 3, 3)
    deformation = -torch.nn.functional.normalize(reference, dim=-1)[:, None] * 0.05
    result = causal_visual_deformation_loss(
        deformation.expand(-1, 5, -1, -1), com, mask, torch.ones(1),
        torch.zeros(1), indices, neighbours, reference_shape=reference,
        rotation=rotation, directional_mvp=True, conditional_terminal=True,
        contact_energy_min_fraction=0.25,
    )
    assert result.restore_or_terminal.item() == 0


def test_v3_top_lift_prefers_upward_motion_of_floor_opposite_band():
    com, _, mask, indices, neighbours = inputs()
    reference = torch.tensor([[[-1.0, 0, -1.0], [0.0, 0, 1.0], [1.0, 0, -1.0]]])
    rotation = torch.eye(3)[None, None].expand(1, 5, 3, 3)
    envelope = torch.tensor([0.0, 2 / 3, 1.0, 2 / 3, 0.0])
    lifted = torch.zeros(1, 5, 3, 3)
    lifted[0, :, 1, 2] = envelope * 0.05 * 0.15
    lifted[0, :, (0, 2), 2] = -lifted[0, :, 1, 2, None] / 2
    contracted = -lifted
    common = dict(
        predicted=None, routed_com=com, point_mask=mask, radius=torch.ones(1),
        floor_z=torch.zeros(1), neighbour_indices=indices,
        neighbour_mask=neighbours, reference_shape=reference,
        rotation=rotation, directional_mvp=True, conditional_terminal=True,
        contact_energy_min_fraction=0.35, top_lift_fraction=0.15,
        object_extent_cap=True, edge_expansion_tolerance=0.05,
    )
    common["predicted"] = lifted
    good = causal_visual_deformation_loss(**common)
    common["predicted"] = contracted
    bad = causal_visual_deformation_loss(**common)
    assert good.top_lift.item() < bad.top_lift.item()


def test_phase_aware_gt_guidance_prefers_matching_contact_and_recovery_motion():
    target = torch.zeros(1, 5, 3, 3)
    target[:, 1, :, 2] = 0.02
    target[:, 2, :, 2] = 0.05
    target[:, 3, :, 2] = 0.03
    target[:, 4, :, 2] = 0.01
    labels = torch.tensor([[1, 2, 4, 5, 6]])
    mask = torch.ones(1, 5, 3, dtype=torch.bool)
    valid_rotation = torch.ones(1, 5, dtype=torch.bool)
    good = phase_aware_gt_deformation_guidance_loss(
        target.clone(), target, mask, valid_rotation, labels, torch.ones(1),
    )
    bad = phase_aware_gt_deformation_guidance_loss(
        torch.zeros_like(target), target, mask, valid_rotation, labels,
        torch.ones(1),
    )
    assert good.total.item() < bad.total.item()


def test_phase_aligned_scalar_guidance_warps_gt_peak_to_causal_peak():
    target = torch.zeros(1, 5, 3, 3)
    target[:, 1, :, 2] = 0.05
    target[:, 2, :, 2] = 0.03
    target[:, 3, :, 2] = 0.01
    envelope = torch.tensor([[0.0, 0.5, 1.0, 0.5, 0.0]])
    aligned = torch.zeros_like(target)
    aligned[:, 1, :, 2] = 0.025
    aligned[:, 2, :, 2] = 0.05
    aligned[:, 3, :, 2] = 0.03
    aligned[:, 4, :, 2] = 0.01
    common = dict(
        target=target, target_mask=torch.ones(1, 5, 3, dtype=torch.bool),
        valid_rotation=torch.ones(1, 5, dtype=torch.bool), radius=torch.ones(1),
        causal_envelope=envelope, causal_peak=torch.tensor([2]),
    )
    good = phase_aligned_gt_scalar_guidance_loss(predicted=aligned, **common)
    bad = phase_aligned_gt_scalar_guidance_loss(
        predicted=torch.zeros_like(target), **common,
    )
    assert good.total.item() < bad.total.item()


def test_top_stability_allows_top_to_trail_bottom_within_margin():
    com, _, mask, indices, neighbours = inputs()
    reference = torch.tensor([[[-1.0, 0, -1.0], [0.0, 0, 1.0], [1.0, 0, -1.0]]])
    rotation = torch.eye(3)[None, None].expand(1, 5, 3, 3)
    envelope = torch.tensor([0.0, 2 / 3, 1.0, 2 / 3, 0.0])
    stable = torch.zeros(1, 5, 3, 3)
    stable[0, :, (0, 2), 2] = envelope[:, None] * 0.05 * 0.2
    stable[0, :, 1, 2] = envelope * 0.05 * 0.1
    collapsing = stable.clone()
    collapsing[0, :, 1, 2] = -envelope * 0.05 * 0.1
    common = dict(
        routed_com=com, point_mask=mask, radius=torch.ones(1),
        floor_z=torch.zeros(1), neighbour_indices=indices,
        neighbour_mask=neighbours, reference_shape=reference,
        rotation=rotation, directional_mvp=True, conditional_terminal=True,
        contact_energy_min_fraction=0.25, top_stability_margin=0.15,
        object_extent_cap=True, edge_expansion_tolerance=0.05,
    )
    good = causal_visual_deformation_loss(predicted=stable, **common)
    bad = causal_visual_deformation_loss(predicted=collapsing, **common)
    assert good.top_stability.item() < bad.top_stability.item()


def test_top_no_down_penalizes_only_significant_downward_top_motion():
    com, _, mask, indices, neighbours = inputs()
    reference = torch.tensor([[[-1.0, 0, -1.0], [0.0, 0, 1.0], [1.0, 0, -1.0]]])
    rotation = torch.eye(3)[None, None].expand(1, 5, 3, 3)
    envelope = torch.tensor([0.0, 2 / 3, 1.0, 2 / 3, 0.0])
    still_top = torch.zeros(1, 5, 3, 3)
    still_top[0, :, (0, 2), 2] = envelope[:, None] * 0.05 * 0.2
    downward_top = still_top.clone()
    downward_top[0, :, 1, 2] = -envelope * 0.05 * 0.1
    common = dict(
        routed_com=com, point_mask=mask, radius=torch.ones(1),
        floor_z=torch.zeros(1), neighbour_indices=indices,
        neighbour_mask=neighbours, reference_shape=reference,
        rotation=rotation, directional_mvp=True, conditional_terminal=True,
        contact_energy_min_fraction=0.25, top_no_down_tolerance=0.03,
        object_extent_cap=True, edge_expansion_tolerance=0.05,
    )
    good = causal_visual_deformation_loss(predicted=still_top, **common)
    bad = causal_visual_deformation_loss(predicted=downward_top, **common)
    assert good.top_no_down.item() < bad.top_no_down.item()


def test_multibounce_envelope_scales_later_impacts_by_apex_drop():
    heights = torch.tensor([[1.0, 0.5, 0.0, 0.5, 0.2, 0.4, 0.3, 0.35, 0.34]])
    com = torch.zeros(1, heights.shape[1], 3)
    com[..., 2] = heights
    envelope, peak, count, secondary = causal_com_floor_multibounce_envelope(
        com, torch.ones(1), torch.zeros(1),
    )
    assert peak.item() == 2
    assert count.item() == 3
    assert torch.allclose(envelope[0, [2, 4, 6]], torch.tensor([1.0, 0.3, 0.1]))
    assert abs(secondary.item() - 0.2) < 1e-6
    phase = multi_bounce_envelope_phase_clock(envelope)
    assert torch.allclose(
        phase[0, [2, 4, 6]], torch.tensor([0.0, -0.7, -0.9]),
    )


def test_multibounce_incremental_guidance_prefers_event_relative_gt():
    envelope = torch.tensor([[0.0, 0.5, 1.0, 0.0, 0.15, 0.3, 0.0]])
    target = torch.zeros(1, 7, 3, 3)
    target[:, 1, :, 2] = 0.025
    target[:, 2, :, 2] = 0.05
    target[:, 3:, :, 2] = 0.02  # residual deformation before bounce two
    target[:, 4, :, 2] = 0.0275
    target[:, 5, :, 2] = 0.035
    good = torch.zeros_like(target)
    good[:, 1, :, 2] = 0.025
    good[:, 2, :, 2] = 0.05
    good[:, 4, :, 2] = 0.0075
    good[:, 5, :, 2] = 0.015
    common = dict(
        target=target, target_mask=torch.ones(1, 7, 3, dtype=torch.bool),
        valid_rotation=torch.ones(1, 7, dtype=torch.bool), radius=torch.ones(1),
        causal_envelope=envelope,
    )
    matched = multi_bounce_gt_incremental_guidance_loss(predicted=good, **common)
    zero = multi_bounce_gt_incremental_guidance_loss(
        predicted=torch.zeros_like(target), **common,
    )
    assert matched.total.item() < zero.total.item()
