from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .deformation_ops import edge_validity, gather_neighbours


EVENT_PHASES = (2, 3, 4)


@dataclass
class CausalEnvelopeLoss:
    total: Tensor
    envelope: Tensor
    temporal: Tensor
    spatial: Tensor
    peak_magnitude: Tensor
    peak_timing_error: Tensor
    envelope_correlation: Tensor
    precontact_magnitude: Tensor


def causal_visual_deformation_loss(
    predicted: Tensor, routed_com: Tensor, point_mask: Tensor,
    radius: Tensor, floor_z: Tensor,
    neighbour_indices: Tensor, neighbour_mask: Tensor,
    peak_fraction: float = 0.05, temporal_weight: float = 0.05,
    spatial_weight: float = 0.01,
) -> CausalEnvelopeLoss:
    """Plausible deformation envelope driven only by the frozen causal pose."""
    if peak_fraction <= 0:
        raise ValueError("causal envelope scales must be positive")
    mask = point_mask[:, None].expand(-1, predicted.shape[1], -1)
    count = mask.sum(-1).clamp_min(1)
    magnitude = torch.sqrt(
        (predicted.square().sum(-1) * mask).sum(-1) / count + 1e-12
    ) / radius[:, None]
    with torch.no_grad():
        height = (routed_com[..., 2] - floor_z[:, None]) / radius[:, None]
        envelope = torch.zeros_like(height)
        causal_peak = torch.zeros(height.shape[0], dtype=torch.long, device=height.device)
        for batch_index in range(height.shape[0]):
            onset = 0
            peak = height[batch_index].argmin()
            causal_peak[batch_index] = peak
            onset_height = height[batch_index, onset]
            peak_height = height[batch_index, peak]
            raw_drop = onset_height - peak_height
            if raw_drop <= 1e-6:
                compression = torch.zeros_like(height[batch_index])
                compression[peak] = 1
            else:
                compression = (
                    (onset_height - height[batch_index]) / raw_drop
                ).clamp(0, 1)
            envelope[batch_index] = compression
    normalized_magnitude = magnitude / peak_fraction
    envelope_loss = F.mse_loss(normalized_magnitude, envelope)

    scale = (peak_fraction * radius)[:, None, None, None].clamp_min(1e-8)
    normalized = predicted / scale
    velocity = normalized[:, 1:] - normalized[:, :-1]
    velocity_mask = mask[:, 1:] & mask[:, :-1]
    velocity_loss = (
        velocity.square().sum(-1) * velocity_mask
    ).sum() / velocity_mask.sum().clamp_min(1)
    acceleration = velocity[:, 1:] - velocity[:, :-1]
    acceleration_mask = velocity_mask[:, 1:] & velocity_mask[:, :-1]
    acceleration_loss = (
        acceleration.square().sum(-1) * acceleration_mask
    ).sum() / acceleration_mask.sum().clamp_min(1)
    temporal = velocity_loss + 0.25 * acceleration_loss

    bt = predicted.shape[0] * predicted.shape[1]
    flat = normalized.reshape(bt, predicted.shape[2], 3)
    indices = neighbour_indices[:, None].expand(
        -1, predicted.shape[1], -1, -1,
    ).reshape(bt, *neighbour_indices.shape[1:])
    neighbour_values = gather_neighbours(flat, indices)
    valid_edges = edge_validity(
        point_mask[:, None].expand(-1, predicted.shape[1], -1).reshape(bt, -1),
        indices,
        neighbour_mask[:, None].expand(-1, predicted.shape[1], -1, -1).reshape(
            bt, *neighbour_mask.shape[1:]
        ),
    )
    spatial = (
        (neighbour_values - flat[:, :, None]).square().sum(-1) * valid_edges
    ).sum() / valid_edges.sum().clamp_min(1)

    predicted_peak = magnitude.argmax(-1)
    peak_timing = (predicted_peak - causal_peak).abs().to(predicted.dtype).mean()
    centred_magnitude = magnitude - magnitude.mean(-1, keepdim=True)
    centred_envelope = envelope - envelope.mean(-1, keepdim=True)
    correlation = F.cosine_similarity(
        centred_magnitude, centred_envelope, dim=-1, eps=1e-6,
    ).mean()
    precontact = envelope < 0.05
    precontact_magnitude = (
        magnitude * precontact
    ).sum() / precontact.sum().clamp_min(1)
    total = envelope_loss + temporal_weight * temporal + spatial_weight * spatial
    return CausalEnvelopeLoss(
        total, envelope_loss, temporal, spatial, magnitude.amax(-1).mean(),
        peak_timing, correlation, precontact_magnitude,
    )


@dataclass
class DeformationShapeLoss:
    amplitude: Tensor
    direction: Tensor
    amplitude_fraction: Tensor
    cosine: Tensor


def deformation_amplitude_direction_loss(
    predicted: Tensor,
    target: Tensor,
    target_mask: Tensor,
    valid_rotation: Tensor,
    stage_labels: Tensor,
    radius: Tensor,
) -> DeformationShapeLoss:
    """Event-only amplitude and direction terms for pure-soft queries."""
    if stage_labels.shape[1] == predicted.shape[1] + 1:
        stage_labels = stage_labels[:, 1:]
    selected = torch.zeros_like(stage_labels, dtype=torch.bool)
    for phase in EVENT_PHASES:
        selected |= stage_labels.eq(phase)
    valid = target_mask & valid_rotation[:, :, None] & selected[:, :, None]
    vector_valid = valid[..., None].to(predicted.dtype)
    count = vector_valid.sum((1, 2, 3)).clamp_min(1)
    floor = (1e-4 * radius).square()
    predicted_rms = torch.sqrt(
        (predicted.square() * vector_valid).sum((1, 2, 3)) / count + floor
    )
    target_rms = torch.sqrt(
        (target.square() * vector_valid).sum((1, 2, 3)) / count + floor
    ).detach()
    amplitude_fraction = predicted_rms / target_rms.clamp_min(1e-12)
    amplitude = F.smooth_l1_loss(
        amplitude_fraction, torch.ones_like(amplitude_fraction), beta=0.1,
    )
    predicted_flat = (predicted * vector_valid).flatten(1)
    target_flat = (target * vector_valid).flatten(1)
    cosine = F.cosine_similarity(
        predicted_flat, target_flat, dim=1, eps=1e-6,
    )
    direction = (1 - cosine).mean()
    return DeformationShapeLoss(
        amplitude, direction, amplitude_fraction.mean(), cosine.mean(),
    )


def event_normalized_deformation_mse(
    predicted: Tensor,
    target: Tensor,
    target_mask: Tensor,
    valid_rotation: Tensor,
    stage_labels: Tensor,
    radius: Tensor,
) -> Tensor:
    """Episode-balanced objective for contact/compression/peak frames."""
    if stage_labels.shape[1] == predicted.shape[1] + 1:
        stage_labels = stage_labels[:, 1:]
    if stage_labels.shape != predicted.shape[:2]:
        raise ValueError("stage labels must align with predicted frames")
    selected = torch.zeros_like(stage_labels, dtype=torch.bool)
    for phase in EVENT_PHASES:
        selected |= stage_labels.eq(phase)
    valid = target_mask & valid_rotation[:, :, None] & selected[:, :, None]
    count = valid.sum((1, 2)).clamp_min(1)
    target_energy = (target.square().sum(-1) * valid).sum((1, 2)) / count
    scale = target_energy.maximum((1e-6 * radius).square()).detach()
    error = ((predicted - target).square().sum(-1) * valid).sum((1, 2)) / count
    return (error / scale).mean()


def event_stabilized_deformation_mse(
    predicted: Tensor,
    target: Tensor,
    target_mask: Tensor,
    valid_rotation: Tensor,
    stage_labels: Tensor,
    radius: Tensor,
    radius_floor_fraction: float = 0.01,
) -> Tensor:
    """One deformation objective for rigid and deformable query objects.

    Soft targets retain event-energy normalization. The radius-relative term
    prevents near-zero rigid target energy from creating unbounded gradients.
    """
    if radius_floor_fraction <= 0:
        raise ValueError("radius floor fraction must be positive")
    if stage_labels.shape[1] == predicted.shape[1] + 1:
        stage_labels = stage_labels[:, 1:]
    if stage_labels.shape != predicted.shape[:2]:
        raise ValueError("stage labels must align with predicted frames")
    selected = torch.zeros_like(stage_labels, dtype=torch.bool)
    for phase in EVENT_PHASES:
        selected |= stage_labels.eq(phase)
    valid = target_mask & valid_rotation[:, :, None] & selected[:, :, None]
    count = valid.sum((1, 2)).clamp_min(1)
    target_energy = (target.square().sum(-1) * valid).sum((1, 2)) / count
    scale = (
        target_energy + (radius_floor_fraction * radius).square()
    ).detach()
    error = ((predicted - target).square().sum(-1) * valid).sum((1, 2)) / count
    return (error / scale).mean()


@dataclass
class InteractionLoss:
    total: Tensor
    contact: Tensor
    event_time: Tensor


def interaction_auxiliary_loss(
    contact_logits: Tensor,
    event_time: Tensor,
    contact_target: Tensor,
    event_time_target: Tensor,
    point_mask: Tensor,
    event_valid: Tensor | None = None,
    contact_weight: float = 1.0,
    event_time_weight: float = 1.0,
) -> InteractionLoss:
    valid_points = point_mask[:, None].expand_as(contact_target)
    contact_raw = F.binary_cross_entropy_with_logits(
        contact_logits, contact_target.to(contact_logits.dtype), reduction="none",
    )
    contact = (contact_raw * valid_points).sum() / valid_points.sum().clamp_min(1)
    if event_valid is None:
        event_valid = torch.ones_like(event_time_target, dtype=torch.bool)
    time_raw = F.smooth_l1_loss(event_time, event_time_target, reduction="none")
    timing = (time_raw * event_valid).sum() / event_valid.sum().clamp_min(1)
    return InteractionLoss(contact_weight * contact + event_time_weight * timing, contact, timing)


def com_mse(predicted: Tensor, target: Tensor, radius: Tensor, frame_valid: Tensor) -> Tensor:
    error = (predicted - target).square().sum(-1) / radius[:, None].square()
    return (error * frame_valid).sum() / frame_valid.sum().clamp_min(1)


@dataclass
class COMTrajectoryLoss:
    total: Tensor
    position: Tensor
    velocity: Tensor
    acceleration: Tensor
    key_horizons: Tensor


def _masked_smooth_l1(error: Tensor, valid: Tensor, beta: float = 0.01) -> Tensor:
    raw = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=beta)
    weight = valid.to(raw.dtype)
    while weight.ndim < raw.ndim:
        weight = weight[..., None]
    return (raw * weight).sum() / weight.expand_as(raw).sum().clamp_min(1)


def com_trajectory_loss(predicted: Tensor, target: Tensor, radius: Tensor, frame_valid: Tensor) -> COMTrajectoryLoss:
    """V4.2-style position, velocity, acceleration, and horizon objective."""
    scale = radius[:, None, None]
    position = _masked_smooth_l1((predicted - target) / scale, frame_valid)
    velocity = _masked_smooth_l1(
        (predicted[:, 1:] - predicted[:, :-1] - target[:, 1:] + target[:, :-1]) / scale,
        frame_valid[:, 1:] & frame_valid[:, :-1],
    )
    acceleration = _masked_smooth_l1(
        (predicted[:, 2:] - 2 * predicted[:, 1:-1] + predicted[:, :-2]
         - target[:, 2:] + 2 * target[:, 1:-1] - target[:, :-2]) / scale,
        frame_valid[:, 2:] & frame_valid[:, 1:-1] & frame_valid[:, :-2],
    )
    indices = [horizon - 1 for horizon in (1, 8, 16, 30, 40, 59) if horizon <= predicted.shape[1]]
    key = _masked_smooth_l1(
        (predicted[:, indices] - target[:, indices]) / scale,
        frame_valid[:, indices],
    )
    total = position + 0.25 * velocity + 0.10 * acceleration + 0.25 * key
    return COMTrajectoryLoss(total, position, velocity, acceleration, key)


def rotation_geodesic_mean(predicted: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    relative = predicted.transpose(-1, -2) @ target
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    angle = torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))
    return (angle * valid).sum() / valid.sum().clamp_min(1)
