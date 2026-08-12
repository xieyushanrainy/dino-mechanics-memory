from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .canonical_geometry import CanonicalTargets


def _masked_soft_min(value: Tensor, mask: Tensor, temperature: float) -> Tensor:
    """Smooth point minimum without the usual point-count-dependent bias."""
    if temperature <= 0:
        raise ValueError("soft-min temperature must be positive")
    valid = mask.to(value.dtype)
    count = valid.sum(-1).clamp_min(1)
    logits = (-value / temperature).masked_fill(~mask, -torch.inf)
    result = -temperature * (torch.logsumexp(logits, -1) - count.log())
    return torch.where(mask.any(-1), result, torch.zeros_like(result))


@dataclass
class FloorConsistencyLoss:
    total: Tensor
    gap: Tensor
    penetration: Tensor
    contact_velocity: Tensor
    predicted_gap: Tensor
    target_gap: Tensor


def floor_consistency_loss(
    predicted_com: Tensor,
    predicted_rotation: Tensor,
    targets: CanonicalTargets,
    point_mask: Tensor,
    floor_z: Tensor,
    *,
    soft_min_temperature: float = 0.01,
    contact_fraction: float = 0.02,
    gap_weight: float = 1.0,
    penetration_weight: float = 2.0,
    contact_velocity_weight: float = 0.25,
) -> FloorConsistencyLoss:
    """Match the rigid-envelope floor clearance and its contact-phase motion.

    All clearances are normalized by object radius.  The target uses the same
    undeformed reference shape and Kabsch gauge as the global motion targets;
    no future trajectory is used as an inference input.
    """
    radius = targets.radius[:, None, None]
    floor = floor_z[:, None, None]
    predicted_points = predicted_com[:, :, None] + torch.einsum(
        "bni,btij->btnj", targets.reference_shape, predicted_rotation,
    )
    target_points = targets.com[:, :, None] + torch.einsum(
        "bni,btij->btnj", targets.reference_shape, targets.rotation,
    )
    predicted_clearance = (predicted_points[..., 2] - floor) / radius
    target_clearance = (target_points[..., 2] - floor) / radius
    frame_valid = point_mask.any(-1) & targets.valid_rotation
    predicted_gap = _masked_soft_min(
        predicted_clearance, point_mask, soft_min_temperature,
    )
    target_gap = _masked_soft_min(
        target_clearance, point_mask, soft_min_temperature,
    )

    gap_raw = F.smooth_l1_loss(
        predicted_gap, target_gap, reduction="none", beta=0.01,
    )
    gap = (gap_raw * frame_valid).sum() / frame_valid.sum().clamp_min(1)
    penetration_raw = F.relu(-predicted_gap).square()
    penetration = (
        penetration_raw * frame_valid
    ).sum() / frame_valid.sum().clamp_min(1)

    pair_valid = frame_valid[:, 1:] & frame_valid[:, :-1]
    contact = target_gap[:, 1:] <= contact_fraction
    velocity_valid = pair_valid & contact
    predicted_velocity = predicted_gap[:, 1:] - predicted_gap[:, :-1]
    target_velocity = target_gap[:, 1:] - target_gap[:, :-1]
    velocity_raw = F.smooth_l1_loss(
        predicted_velocity, target_velocity, reduction="none", beta=0.01,
    )
    contact_velocity = (
        velocity_raw * velocity_valid
    ).sum() / velocity_valid.sum().clamp_min(1)
    total = (
        gap_weight * gap
        + penetration_weight * penetration
        + contact_velocity_weight * contact_velocity
    )
    return FloorConsistencyLoss(
        total, gap, penetration, contact_velocity,
        predicted_gap, target_gap,
    )
