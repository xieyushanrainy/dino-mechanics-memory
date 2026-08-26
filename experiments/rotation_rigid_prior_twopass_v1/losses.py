"""Training objective and diagnostics for the isolated two-pass trunk."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import (
    CanonicalTargets,
    canonical_targets,
    rotation_geodesic,
    rotation_matrix_to_vector,
)

from .model import TwoPassPhysicalOutput


def _weighted_huber(values: Tensor, mask: Tensor, beta: float = 0.01) -> Tensor:
    raw = F.smooth_l1_loss(
        values, torch.zeros_like(values), reduction="none", beta=beta,
    )
    while mask.ndim < raw.ndim:
        mask = mask[..., None]
    weight = mask.to(raw.dtype)
    return (raw * weight).sum() / weight.expand_as(raw).sum().clamp_min(1)


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1)


def _relative_rotation_vector(rotation: Tensor) -> Tensor:
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    return rotation_matrix_to_vector(relative)


@dataclass
class TwoPassPhysicalLoss:
    total: Tensor
    com_total: Tensor
    com_position: Tensor
    com_velocity: Tensor
    com_acceleration: Tensor
    final_rotation: Tensor
    provisional_rotation: Tensor
    rotation_key: Tensor
    rotation_event: Tensor
    angular_velocity: Tensor
    angular_acceleration: Tensor
    rigid_fit: Tensor
    predicted_rotation_degrees: Tensor
    target_rotation_degrees: Tensor
    rotation_magnitude_ratio: Tensor


def two_pass_physical_loss(
    output: TwoPassPhysicalOutput,
    batch: dict,
    targets: CanonicalTargets | None = None,
    rotation_frame_weights: Tensor | None = None,
    *,
    beta: float = 0.01,
    com_weight: float = 1.0,
    rotation_weight: float = 2.0,
    provisional_weight: float = 0.5,
    angular_velocity_weight: float = 0.25,
    angular_acceleration_weight: float = 0.10,
) -> TwoPassPhysicalLoss:
    if targets is None:
        targets = canonical_targets(
            batch["x1"], batch["target"],
            batch["input_mask"], batch["target_mask"],
        )
    mask = batch["target_mask"]
    frame_valid = mask.any(2)
    rotation_mask = targets.valid_rotation & frame_valid
    radius = targets.radius

    com_position = _weighted_huber(
        (output.com - targets.com) / radius[:, None, None], frame_valid, beta,
    )
    com_velocity = _weighted_huber(
        (output.com[:, 1:] - output.com[:, :-1]
         - targets.com[:, 1:] + targets.com[:, :-1])
        / radius[:, None, None],
        frame_valid[:, 1:] & frame_valid[:, :-1], beta,
    )
    com_acceleration = _weighted_huber(
        (output.com[:, 2:] - 2 * output.com[:, 1:-1] + output.com[:, :-2]
         - targets.com[:, 2:] + 2 * targets.com[:, 1:-1]
         - targets.com[:, :-2]) / radius[:, None, None],
        frame_valid[:, 2:] & frame_valid[:, 1:-1] & frame_valid[:, :-2], beta,
    )
    com_total = com_position + 0.25 * com_velocity + 0.10 * com_acceleration

    final_error = rotation_geodesic(output.rotation, targets.rotation) / torch.pi
    provisional_error = (
        rotation_geodesic(output.provisional_rotation, targets.rotation)
        / torch.pi
    )
    final_rotation = _masked_mean(final_error, rotation_mask)
    provisional_rotation = _masked_mean(provisional_error, rotation_mask)
    key = [
        horizon - 1 for horizon in (1, 8, 16, 30, 40, 59)
        if horizon <= output.rotation.shape[1]
    ]
    rotation_key = _masked_mean(
        final_error[:, key], rotation_mask[:, key],
    )
    if rotation_frame_weights is None:
        rotation_event = final_rotation.new_zeros(())
    else:
        event_weight = rotation_frame_weights * rotation_mask
        rotation_event = _masked_mean(final_error, event_weight)

    pair_valid = rotation_mask[:, 1:] & rotation_mask[:, :-1]
    predicted_omega = _relative_rotation_vector(output.rotation)
    target_omega = _relative_rotation_vector(targets.rotation)
    angular_velocity = _weighted_huber(
        (predicted_omega - target_omega) / torch.pi, pair_valid, beta,
    )
    acceleration_valid = pair_valid[:, 1:] & pair_valid[:, :-1]
    angular_acceleration = _weighted_huber(
        (predicted_omega[:, 1:] - predicted_omega[:, :-1]
         - target_omega[:, 1:] + target_omega[:, :-1]) / torch.pi,
        acceleration_valid, beta,
    )

    rigid_objects = torch.tensor(
        [family == "rigid" for family in batch["family"]],
        device=output.com.device, dtype=torch.bool,
    )
    rigid_mask = mask & rigid_objects[:, None, None]
    predicted_rigid = torch.einsum(
        "bni,btij->btnj", targets.reference_shape, output.rotation,
    )
    target_rigid = torch.einsum(
        "bni,btij->btnj", targets.reference_shape, targets.rotation,
    )
    rigid_fit = _weighted_huber(
        (predicted_rigid - target_rigid)
        / radius[:, None, None, None], rigid_mask, beta,
    )
    rotation_total = (
        final_rotation + 0.25 * rotation_key + 0.50 * rotation_event
        + provisional_weight * provisional_rotation
        + angular_velocity_weight * angular_velocity
        + angular_acceleration_weight * angular_acceleration
        + 0.25 * rigid_fit
    )
    total = com_weight * com_total + rotation_weight * rotation_total

    eye = torch.eye(
        3, device=output.rotation.device, dtype=output.rotation.dtype,
    ).expand_as(output.rotation)
    predicted_magnitude = _masked_mean(
        rotation_geodesic(eye, output.rotation), rotation_mask,
    )
    target_magnitude = _masked_mean(
        rotation_geodesic(eye, targets.rotation), rotation_mask,
    )
    ratio = predicted_magnitude / target_magnitude.clamp_min(1e-6)
    degrees = output.rotation.new_tensor(180.0 / torch.pi)
    return TwoPassPhysicalLoss(
        total=total,
        com_total=com_total,
        com_position=com_position,
        com_velocity=com_velocity,
        com_acceleration=com_acceleration,
        final_rotation=final_rotation,
        provisional_rotation=provisional_rotation,
        rotation_key=rotation_key,
        rotation_event=rotation_event,
        angular_velocity=angular_velocity,
        angular_acceleration=angular_acceleration,
        rigid_fit=rigid_fit,
        predicted_rotation_degrees=predicted_magnitude * degrees,
        target_rotation_degrees=target_magnitude * degrees,
        rotation_magnitude_ratio=ratio,
    )
