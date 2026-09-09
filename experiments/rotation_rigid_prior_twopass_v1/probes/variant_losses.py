"""Parameterised variants of the two-pass objective, for E3/E4 ablations.

Mirrors ``experiments.rotation_rigid_prior_twopass_v1.losses`` term for term and
weight for weight. Only three things are switchable:

* ``metric``          -- ``geodesic`` (current) or ``chordal`` (normalised to
                         the same 0..1 range so loss scale is comparable);
* ``angular_beta``    -- Huber knee for the angular velocity/acceleration terms;
* ``offset_weight``   -- weight of a direct auxiliary target on the Kabsch
                         offset field, bypassing the SVD backward.

Every other coefficient is inherited unchanged so that arms differ in exactly
one declared respect.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import (
    CanonicalTargets,
    canonical_targets,
    rotation_chordal,
    rotation_geodesic,
    rotation_matrix_to_vector,
)

DEG = 180.0 / math.pi


@dataclass(frozen=True)
class Variant:
    name: str
    metric: str = "geodesic"
    angular_beta: float = 0.01
    offset_weight: float = 0.0
    clip: float = 1.0
    soft_rotation_weight: float = 1.0
    # Relative (per-step) rotations are ~0.0145 rad on this data. Normalising
    # them by pi, as the absolute rotation terms are, crushes them by ~60x and
    # parks them inside any Huber knee -- E2 shows the terms are inert and that
    # lowering beta does not rescue them. Normalising by a per-step scale
    # instead puts them on an O(1) footing.
    angular_scale: float = math.pi


def _huber(values: Tensor, mask: Tensor, beta: float) -> Tensor:
    raw = F.smooth_l1_loss(
        values, torch.zeros_like(values), reduction="none", beta=beta,
    )
    while mask.ndim < raw.ndim:
        mask = mask[..., None]
    weight = mask.to(raw.dtype)
    return (raw * weight).sum() / weight.expand_as(raw).sum().clamp_min(1)


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1)


def _relative(rotation: Tensor) -> Tensor:
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    return rotation_matrix_to_vector(relative)


def variant_loss(
    output,
    batch: dict,
    variant: Variant,
    targets: CanonicalTargets | None = None,
    rotation_frame_weights: Tensor | None = None,
    *,
    com_weight: float = 1.0,
    rotation_weight: float = 2.0,
    provisional_weight: float = 0.5,
) -> tuple[Tensor, dict]:
    if targets is None:
        targets = canonical_targets(
            batch["x1"], batch["target"], batch["input_mask"], batch["target_mask"],
        )
    beta = 0.01
    mask = batch["target_mask"]
    frame_valid = mask.any(2)
    rotation_mask = targets.valid_rotation & frame_valid
    radius = targets.radius

    com_position = _huber(
        (output.com - targets.com) / radius[:, None, None], frame_valid, beta,
    )
    com_velocity = _huber(
        (output.com[:, 1:] - output.com[:, :-1]
         - targets.com[:, 1:] + targets.com[:, :-1]) / radius[:, None, None],
        frame_valid[:, 1:] & frame_valid[:, :-1], beta,
    )
    com_acceleration = _huber(
        (output.com[:, 2:] - 2 * output.com[:, 1:-1] + output.com[:, :-2]
         - targets.com[:, 2:] + 2 * targets.com[:, 1:-1] - targets.com[:, :-2])
        / radius[:, None, None],
        frame_valid[:, 2:] & frame_valid[:, 1:-1] & frame_valid[:, :-2], beta,
    )
    com_total = com_position + 0.25 * com_velocity + 0.10 * com_acceleration

    direct_raw = getattr(output, "final_raw_matrix", None)
    if direct_raw is not None:
        # Direct 9D control: train the unconstrained matrix with squared
        # Frobenius distance. SVD is used only on a detached path in the head.
        final_error = (
            (direct_raw - targets.rotation).square().sum((-1, -2)) / 8.0
        )
        provisional_error = rotation_geodesic(
            output.provisional_rotation, targets.rotation,
        ) / math.pi
    elif variant.metric == "geodesic":
        final_error = rotation_geodesic(output.rotation, targets.rotation) / math.pi
        provisional_error = rotation_geodesic(
            output.provisional_rotation, targets.rotation,
        ) / math.pi
    elif variant.metric == "chordal":
        final_error = rotation_chordal(output.rotation, targets.rotation) / 4.0
        provisional_error = rotation_chordal(
            output.provisional_rotation, targets.rotation,
        ) / 4.0
    else:
        raise ValueError(f"unknown metric {variant.metric}")

    # The family weight must SCALE the rotation objective, not ride inside a
    # normalised weighted mean: with batch_size=1 (which is what the trainer
    # uses) sum(e*w*m)/sum(w*m) cancels a constant w exactly, so a "family
    # weight" applied that way is a no-op. It is applied to rotation_total
    # below instead. Exact for batch_size=1; for larger batches this scales the
    # batch by its mean family weight rather than per sample.
    family_scale = torch.tensor(
        [1.0 if family == "rigid" else variant.soft_rotation_weight
         for family in batch["family"]],
        device=output.com.device, dtype=final_error.dtype,
    ).mean()

    final_rotation = _masked_mean(final_error, rotation_mask)
    provisional_rotation = _masked_mean(provisional_error, rotation_mask)
    key = [h - 1 for h in (1, 8, 16, 30, 40, 59) if h <= output.rotation.shape[1]]
    rotation_key = _masked_mean(final_error[:, key], rotation_mask[:, key])
    if rotation_frame_weights is None:
        rotation_event = final_rotation.new_zeros(())
    else:
        rotation_event = _masked_mean(
            final_error, rotation_frame_weights * rotation_mask,
        )

    pair = rotation_mask[:, 1:] & rotation_mask[:, :-1]
    predicted_omega = _relative(output.rotation)
    target_omega = _relative(targets.rotation)
    scale = variant.angular_scale
    angular_velocity = _huber(
        (predicted_omega - target_omega) / scale, pair, variant.angular_beta,
    )
    angular_acceleration = _huber(
        (predicted_omega[:, 1:] - predicted_omega[:, :-1]
         - target_omega[:, 1:] + target_omega[:, :-1]) / scale,
        pair[:, 1:] & pair[:, :-1], variant.angular_beta,
    )

    rigid = torch.tensor(
        [family == "rigid" for family in batch["family"]],
        device=output.com.device, dtype=torch.bool,
    )
    predicted_rigid = torch.einsum(
        "bni,btij->btnj", targets.reference_shape, output.rotation,
    )
    target_rigid = torch.einsum(
        "bni,btij->btnj", targets.reference_shape, targets.rotation,
    )
    rigid_fit = _huber(
        (predicted_rigid - target_rigid) / radius[:, None, None, None],
        mask & rigid[:, None, None], beta,
    )

    offset_auxiliary = final_rotation.new_zeros(())
    if variant.offset_weight > 0.0:
        normalized = targets.reference_shape / radius[:, None, None]
        desired = torch.einsum(
            "bni,btij->btnj", normalized, targets.rotation,
        ) - normalized[:, None]
        point_valid = mask & rotation_mask[..., None]
        offset_auxiliary = (
            _huber(output.final_offset - desired, point_valid, beta)
            + _huber(output.provisional_offset - desired, point_valid, beta)
        )

    rotation_total = family_scale * (
        final_rotation + 0.25 * rotation_key + 0.50 * rotation_event
        + provisional_weight * provisional_rotation
        + 0.25 * angular_velocity + 0.10 * angular_acceleration
        + 0.25 * rigid_fit
        + variant.offset_weight * offset_auxiliary
    )
    total = com_weight * com_total + rotation_weight * rotation_total

    with torch.no_grad():
        eye = torch.eye(
            3, device=output.rotation.device, dtype=output.rotation.dtype,
        ).expand_as(output.rotation)
        geodesic_degrees = rotation_geodesic(
            output.rotation, targets.rotation,
        ) * DEG
        metrics = {
            "total": float(total),
            "com_total": float(com_total),
            "rotation_geodesic_degrees": float(
                _masked_mean(geodesic_degrees, rotation_mask)
            ),
            "predicted_magnitude_degrees": float(
                _masked_mean(rotation_geodesic(eye, output.rotation) * DEG,
                             rotation_mask)
            ),
            "target_magnitude_degrees": float(
                _masked_mean(rotation_geodesic(eye, targets.rotation) * DEG,
                             rotation_mask)
            ),
            "angular_velocity": float(angular_velocity),
            "offset_auxiliary": float(offset_auxiliary),
            "rigid_fit": float(rigid_fit),
        }
        for horizon in (1, 8, 16, 30, 40, 59):
            step = horizon - 1
            if step < output.rotation.shape[1]:
                metrics[f"error@H{horizon}"] = float(
                    _masked_mean(geodesic_degrees[:, step:step + 1],
                                 rotation_mask[:, step:step + 1])
                )
                metrics[f"predicted_magnitude@H{horizon}"] = float(
                    _masked_mean(
                        (rotation_geodesic(eye, output.rotation) * DEG)[:, step:step + 1],
                        rotation_mask[:, step:step + 1],
                    )
                )
                metrics[f"target_magnitude@H{horizon}"] = float(
                    _masked_mean(
                        (rotation_geodesic(eye, targets.rotation) * DEG)[:, step:step + 1],
                        rotation_mask[:, step:step + 1],
                    )
                )
    return total, metrics


VARIANTS = {
    v.name: v for v in (
        Variant("baseline"),
        Variant("baseline_noclip", clip=float("inf")),
        Variant("chordal", metric="chordal"),
        Variant("offset_aux", offset_weight=0.5),
        Variant("angular_beta", angular_beta=1e-3),
        Variant("combined", metric="chordal", angular_beta=1e-3, offset_weight=0.5),
        # E1 1.3: predicted rotation magnitude is nearly horizon-independent.
        # Rescaled angular terms are the principled lever for that.
        Variant("angular_scaled", angular_scale=0.05),
        # E1 1.5: the soft cohort beats the information-free floor by 3.7% yet
        # supplies half the rotation gradient. 0.25 matches the upstream v42
        # family weight named in the diagnosis section 3.3.
        Variant("soft_quarter", soft_rotation_weight=0.25),
        Variant("chordal_soft_quarter", metric="chordal", soft_rotation_weight=0.25),
        Variant(
            "full", metric="chordal", soft_rotation_weight=0.25,
            angular_scale=0.05, offset_weight=0.5,
        ),
    )
}
