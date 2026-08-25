from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .deformation_ops import edge_validity, gather_neighbours
from .event_stages import ImpactStage


EVENT_PHASES = (2, 3, 4)


@dataclass
class PhaseAwareGTGuidanceLoss:
    total: Tensor
    precontact_zero: Tensor
    contact_magnitude: Tensor
    contact_profile: Tensor
    contact_vector: Tensor
    recovery_magnitude_velocity: Tensor
    recovery_vector_velocity: Tensor


@dataclass
class PhaseAlignedGTScalarLoss:
    total: Tensor
    contact_magnitude: Tensor
    recovery_magnitude_velocity: Tensor


def _rms_deformation(
    values: Tensor, valid: Tensor, radius: Tensor,
) -> Tensor:
    magnitude = torch.linalg.vector_norm(
        values / radius[:, None, None, None].clamp_min(1e-8), dim=-1,
    )
    return torch.sqrt(
        (magnitude.square() * valid).sum(-1)
        / valid.sum(-1).clamp_min(1) + 1e-12
    )


def _active_lobes(envelope: Tensor, threshold: float = 1e-6):
    """Yield inclusive non-zero lobe bounds for one envelope."""
    active = envelope > threshold
    padded = torch.cat((active.new_zeros(1), active, active.new_zeros(1)))
    transitions = padded[1:].to(torch.int8) - padded[:-1].to(torch.int8)
    starts = torch.where(transitions == 1)[0]
    ends = torch.where(transitions == -1)[0] - 1
    return zip(starts.tolist(), ends.tolist())


def multi_bounce_gt_incremental_guidance_loss(
    predicted: Tensor, target: Tensor, target_mask: Tensor,
    valid_rotation: Tensor, radius: Tensor, causal_envelope: Tensor,
) -> PhaseAlignedGTScalarLoss:
    """Guide event-relative GT magnitude on each causal bounce lobe."""
    valid = target_mask & valid_rotation[:, :, None]
    predicted_rms = _rms_deformation(predicted, valid, radius)
    target_rms = _rms_deformation(target.detach(), valid, radius).detach()
    aligned = torch.zeros_like(target_rms)
    active = torch.zeros_like(causal_envelope, dtype=torch.bool)
    for batch_index in range(target.shape[0]):
        for active_start, active_end in _active_lobes(causal_envelope[batch_index]):
            start = max(active_start - 1, 0)
            end = min(active_end + 1, target.shape[1] - 1)
            peak = int(causal_envelope[batch_index, start:end + 1].argmax()) + start
            source = target_rms[batch_index, start:end + 1]
            incremental = (source - source[0]).clamp_min(0)
            source_peak = int(incremental.argmax())
            left = F.interpolate(
                incremental[:source_peak + 1][None, None],
                size=peak - start + 1, mode="linear", align_corners=True,
            )[0, 0]
            aligned[batch_index, start:peak + 1] = left
            if end > peak:
                right = F.interpolate(
                    incremental[source_peak:][None, None],
                    size=end - peak + 1, mode="linear", align_corners=True,
                )[0, 0]
                aligned[batch_index, peak:end + 1] = right
            active[batch_index, start:end + 1] = True
    active &= valid.any(-1)
    zero = predicted.new_zeros(())
    magnitude = F.smooth_l1_loss(
        predicted_rms[active], aligned[active], beta=0.01,
    ) if active.any() else zero
    falling = causal_envelope[:, 1:] < causal_envelope[:, :-1] - 1e-4
    recovery_pairs = falling & valid[:, 1:].any(-1) & valid[:, :-1].any(-1)
    predicted_velocity = predicted_rms[:, 1:] - predicted_rms[:, :-1]
    target_velocity = aligned[:, 1:] - aligned[:, :-1]
    recovery_velocity = F.smooth_l1_loss(
        predicted_velocity[recovery_pairs], target_velocity[recovery_pairs],
        beta=0.01,
    ) if recovery_pairs.any() else zero
    total = magnitude + 0.5 * recovery_velocity
    return PhaseAlignedGTScalarLoss(total, magnitude, recovery_velocity)


def phase_aligned_gt_scalar_guidance_loss(
    predicted: Tensor, target: Tensor, target_mask: Tensor,
    valid_rotation: Tensor, radius: Tensor,
    causal_envelope: Tensor, causal_peak: Tensor,
) -> PhaseAlignedGTScalarLoss:
    """Pose-invariant GT magnitude guidance warped onto the causal clock."""
    valid = target_mask & valid_rotation[:, :, None]
    scale = radius[:, None, None].clamp_min(1e-8)
    predicted_magnitude = torch.linalg.vector_norm(
        predicted / scale[..., None], dim=-1,
    )
    target_magnitude = torch.linalg.vector_norm(
        target.detach() / scale[..., None], dim=-1,
    )
    count = valid.sum(-1).clamp_min(1)
    predicted_rms = torch.sqrt(
        (predicted_magnitude.square() * valid).sum(-1) / count + 1e-12
    )
    target_rms = torch.sqrt(
        (target_magnitude.square() * valid).sum(-1) / count + 1e-12
    ).detach()

    aligned = torch.zeros_like(target_rms)
    for batch_index in range(target.shape[0]):
        valid_frames = torch.where(valid[batch_index].any(-1))[0]
        if not len(valid_frames):
            continue
        source = target_rms[batch_index, valid_frames]
        source_peak = int(source.argmax())
        destination_peak = int(causal_peak[batch_index])
        compression = F.interpolate(
            source[:source_peak + 1][None, None],
            size=destination_peak + 1, mode="linear", align_corners=True,
        )[0, 0]
        aligned[batch_index, :destination_peak + 1] = compression
        recovery_length = target.shape[1] - destination_peak
        if recovery_length > 1:
            recovery_source = source[source_peak:]
            recovery = F.interpolate(
                recovery_source[None, None], size=recovery_length,
                mode="linear", align_corners=True,
            )[0, 0]
            aligned[batch_index, destination_peak:] = recovery

    frame = torch.arange(target.shape[1], device=target.device)[None]
    compression_mask = (
        (frame <= causal_peak[:, None]) & (causal_envelope >= 0.05)
        & valid.any(-1)
    )
    zero = predicted.new_zeros(())
    contact_magnitude = F.smooth_l1_loss(
        predicted_rms[compression_mask], aligned[compression_mask], beta=0.01,
    ) if compression_mask.any() else zero
    falling = causal_envelope[:, 1:] < causal_envelope[:, :-1] - 1e-4
    recovery_pairs = falling & valid[:, 1:].any(-1) & valid[:, :-1].any(-1)
    predicted_velocity = predicted_rms[:, 1:] - predicted_rms[:, :-1]
    target_velocity = aligned[:, 1:] - aligned[:, :-1]
    recovery_magnitude_velocity = F.smooth_l1_loss(
        predicted_velocity[recovery_pairs], target_velocity[recovery_pairs],
        beta=0.01,
    ) if recovery_pairs.any() else zero
    total = contact_magnitude + 0.5 * recovery_magnitude_velocity
    return PhaseAlignedGTScalarLoss(
        total, contact_magnitude, recovery_magnitude_velocity,
    )


def phase_aware_gt_deformation_guidance_loss(
    predicted: Tensor, target: Tensor, target_mask: Tensor,
    valid_rotation: Tensor, stage_labels: Tensor, radius: Tensor,
) -> PhaseAwareGTGuidanceLoss:
    """Training-only GT guidance without replacing the causal objective."""
    if stage_labels.shape[1] == predicted.shape[1] + 1:
        stage_labels = stage_labels[:, 1:]
    if stage_labels.shape != predicted.shape[:2]:
        raise ValueError("GT guidance stages must align with predicted frames")
    valid = target_mask & valid_rotation[:, :, None]
    frame_valid = valid.any(-1)
    scale = radius[:, None, None].clamp_min(1e-8)
    predicted_normalized = predicted / scale[..., None]
    target_normalized = target.detach() / scale[..., None]
    predicted_point_magnitude = torch.linalg.vector_norm(
        predicted_normalized, dim=-1,
    )
    target_point_magnitude = torch.linalg.vector_norm(
        target_normalized, dim=-1,
    )
    count = valid.sum(-1).clamp_min(1)
    predicted_rms = torch.sqrt(
        (predicted_point_magnitude.square() * valid).sum(-1) / count + 1e-12
    )
    target_rms = torch.sqrt(
        (target_point_magnitude.square() * valid).sum(-1) / count + 1e-12
    ).detach()

    precontact = stage_labels.eq(int(ImpactStage.FREE_FLIGHT)) & frame_valid
    contact = (
        stage_labels.eq(int(ImpactStage.CONTACT_ONSET))
        | stage_labels.eq(int(ImpactStage.COMPRESSION))
        | stage_labels.eq(int(ImpactStage.PEAK_DEFORMATION))
    ) & frame_valid
    recovery = (
        stage_labels.eq(int(ImpactStage.RECOVERY))
        | stage_labels.eq(int(ImpactStage.POST_PRIMARY_EVENT))
    ) & frame_valid

    zero = predicted.new_zeros(())
    precontact_zero = (
        predicted_rms[precontact].square().mean() if precontact.any() else zero
    )
    contact_magnitude = F.smooth_l1_loss(
        predicted_rms[contact], target_rms[contact], beta=0.01,
    ) if contact.any() else zero
    contact_points = contact[..., None] & valid
    contact_profile = F.smooth_l1_loss(
        predicted_point_magnitude[contact_points],
        target_point_magnitude[contact_points], beta=0.01,
    ) if contact_points.any() else zero
    contact_vector = F.smooth_l1_loss(
        predicted_normalized[contact_points],
        target_normalized[contact_points], beta=0.02,
    ) if contact_points.any() else zero

    pair_valid = valid[:, 1:] & valid[:, :-1]
    recovery_pairs = recovery[:, 1:] & recovery[:, :-1] & pair_valid.any(-1)
    predicted_magnitude_velocity = predicted_rms[:, 1:] - predicted_rms[:, :-1]
    target_magnitude_velocity = (target_rms[:, 1:] - target_rms[:, :-1]).detach()
    recovery_magnitude_velocity = F.smooth_l1_loss(
        predicted_magnitude_velocity[recovery_pairs],
        target_magnitude_velocity[recovery_pairs], beta=0.01,
    ) if recovery_pairs.any() else zero
    recovery_point_pairs = recovery_pairs[..., None] & pair_valid
    predicted_vector_velocity = (
        predicted_normalized[:, 1:] - predicted_normalized[:, :-1]
    )
    target_vector_velocity = (
        target_normalized[:, 1:] - target_normalized[:, :-1]
    ).detach()
    recovery_vector_velocity = F.smooth_l1_loss(
        predicted_vector_velocity[recovery_point_pairs],
        target_vector_velocity[recovery_point_pairs], beta=0.02,
    ) if recovery_point_pairs.any() else zero

    total = (
        0.5 * precontact_zero
        + contact_magnitude
        + 0.25 * contact_profile
        + 0.1 * contact_vector
        + 0.5 * recovery_magnitude_velocity
        + 0.1 * recovery_vector_velocity
    )
    return PhaseAwareGTGuidanceLoss(
        total, precontact_zero, contact_magnitude, contact_profile,
        contact_vector, recovery_magnitude_velocity, recovery_vector_velocity,
    )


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
    peak_band: Tensor
    compression: Tensor
    restoration: Tensor
    preimpact: Tensor
    restore_or_terminal: Tensor
    strain_cap: Tensor
    contact_energy_share: Tensor
    contact_energy_fraction: Tensor
    top_lift: Tensor
    top_stability: Tensor
    top_no_down: Tensor
    bounce_count: Tensor
    secondary_bounce_scale: Tensor


def causal_com_floor_envelope(
    routed_com: Tensor, radius: Tensor, floor_z: Tensor,
) -> tuple[Tensor, Tensor]:
    """Frozen-pose compression envelope and its per-example peak frame."""
    height = (routed_com[..., 2] - floor_z[:, None]) / radius[:, None]
    envelope = torch.zeros_like(height)
    causal_peak = torch.zeros(height.shape[0], dtype=torch.long, device=height.device)
    for batch_index in range(height.shape[0]):
        peak = height[batch_index].argmin()
        causal_peak[batch_index] = peak
        raw_drop = height[batch_index, 0] - height[batch_index, peak]
        if raw_drop <= 1e-6:
            envelope[batch_index, peak] = 1
        else:
            envelope[batch_index] = (
                (height[batch_index, 0] - height[batch_index]) / raw_drop
            ).clamp(0, 1)
    return envelope, causal_peak


def causal_com_floor_multibounce_envelope(
    routed_com: Tensor, radius: Tensor, floor_z: Tensor,
    minimum_drop_fraction: float = 0.01,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build separate, severity-scaled lobes from routed COM bounces."""
    if minimum_drop_fraction < 0:
        raise ValueError("minimum bounce drop must be non-negative")
    height = (routed_com[..., 2] - floor_z[:, None]) / radius[:, None]
    envelope = torch.zeros_like(height)
    primary_peak = torch.zeros(height.shape[0], dtype=torch.long, device=height.device)
    event_count = torch.zeros(height.shape[0], dtype=height.dtype, device=height.device)
    secondary_scale = torch.zeros_like(event_count)
    for batch_index in range(height.shape[0]):
        values = height[batch_index]
        candidates = [
            frame for frame in range(1, len(values) - 1)
            if values[frame] <= values[frame - 1]
            and values[frame] < values[frame + 1]
        ]
        accepted: list[tuple[int, int, int, Tensor]] = []
        previous_minimum = 0
        for candidate_index, peak in enumerate(candidates):
            preceding = int(values[previous_minimum:peak + 1].argmax()) + previous_minimum
            next_minimum = (
                candidates[candidate_index + 1]
                if candidate_index + 1 < len(candidates) else len(values) - 1
            )
            following = int(values[peak:next_minimum + 1].argmax()) + peak
            drop = values[preceding] - values[peak]
            previous_minimum = peak
            if preceding < peak and following > peak and drop >= minimum_drop_fraction:
                accepted.append((preceding, peak, following, drop))
        if not accepted:
            fallback = int(values.argmin())
            envelope[batch_index, fallback] = 1
            primary_peak[batch_index] = fallback
            continue
        first_drop = accepted[0][3].clamp_min(1e-6)
        primary_peak[batch_index] = accepted[0][1]
        event_count[batch_index] = len(accepted)
        scales = []
        for preceding, peak, following, drop in accepted:
            scale = (drop / first_drop).clamp(0, 1)
            scales.append(scale)
            compression_drop = (values[preceding] - values[peak]).clamp_min(1e-6)
            compression = scale * (
                values[preceding] - values[preceding:peak + 1]
            ) / compression_drop
            recovery_height = (values[following] - values[peak]).clamp_min(1e-6)
            recovery = scale * (
                values[following] - values[peak:following + 1]
            ) / recovery_height
            envelope[batch_index, preceding:peak + 1] = torch.maximum(
                envelope[batch_index, preceding:peak + 1],
                torch.minimum(compression.clamp_min(0), scale),
            )
            envelope[batch_index, peak:following + 1] = torch.maximum(
                envelope[batch_index, peak:following + 1],
                torch.minimum(recovery.clamp_min(0), scale),
            )
        if len(scales) > 1:
            secondary_scale[batch_index] = torch.stack(scales[1:]).mean()
    return envelope, primary_peak, event_count, secondary_scale


def causal_envelope_phase_clock(envelope: Tensor, causal_peak: Tensor) -> Tensor:
    """Map causal compression/restoration to memory phases [-1, 0, +1]."""
    phase = torch.empty_like(envelope)
    for batch_index, peak_value in enumerate(causal_peak):
        peak = int(peak_value)
        phase[batch_index, :peak + 1] = envelope[batch_index, :peak + 1] - 1
        phase[batch_index, peak + 1:] = 1 - envelope[batch_index, peak + 1:]
    return phase.clamp(-1, 1)


def multi_bounce_envelope_phase_clock(envelope: Tensor) -> Tensor:
    """Reset compression/restoration phase for every causal bounce lobe."""
    phase = torch.ones_like(envelope)
    for batch_index in range(envelope.shape[0]):
        for start, end in _active_lobes(envelope[batch_index]):
            peak = int(envelope[batch_index, start:end + 1].argmax()) + start
            phase[batch_index, start:peak + 1] = (
                envelope[batch_index, start:peak + 1] - 1
            )
            phase[batch_index, peak + 1:end + 1] = (
                1 - envelope[batch_index, peak + 1:end + 1]
            )
    return phase.clamp(-1, 1)


def causal_visual_deformation_loss(
    predicted: Tensor, routed_com: Tensor, point_mask: Tensor,
    radius: Tensor, floor_z: Tensor,
    neighbour_indices: Tensor, neighbour_mask: Tensor,
    peak_fraction: float = 0.05, temporal_weight: float = 0.05,
    spatial_weight: float = 0.01,
    reference_shape: Tensor | None = None, rotation: Tensor | None = None,
    directional_mvp: bool = False, expansion_tolerance: float = 0.02,
    conditional_terminal: bool = False,
    contact_energy_min_fraction: float | None = None,
    top_lift_fraction: float | None = None,
    top_stability_margin: float | None = None,
    top_no_down_tolerance: float | None = None,
    multi_bounce: bool = False,
    object_extent_cap: bool = False,
    edge_expansion_tolerance: float | None = None,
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
        if multi_bounce:
            envelope, causal_peak, bounce_count, secondary_bounce_scale = (
                causal_com_floor_multibounce_envelope(
                    routed_com, radius, floor_z,
                )
            )
        else:
            envelope, causal_peak = causal_com_floor_envelope(
                routed_com, radius, floor_z,
            )
            bounce_count = predicted.new_ones(predicted.shape[0])
            secondary_bounce_scale = predicted.new_zeros(predicted.shape[0])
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
    zero = predicted.new_zeros(())
    peak_band = compression = restoration = preimpact_loss = terminal = strain_cap = zero
    contact_energy_share = zero
    contact_energy_fraction = zero
    top_lift = zero
    top_stability = zero
    top_no_down = zero
    if directional_mvp:
        if reference_shape is None or rotation is None:
            raise ValueError("directional causal loss requires reference shape and rotation")
        if expansion_tolerance < 0:
            raise ValueError("expansion tolerance must be non-negative")

        # A soft 10% band protects the learned peak without requiring one exact
        # value.  This is separate from the frame-wise envelope fit.
        relative_peak = magnitude.amax(-1) / peak_fraction
        peak_band = F.relu((relative_peak - 1).abs() - 0.10).square().mean()

        # The canonical direction that maps to world-space floor-up under the
        # routed row-vector rotation convention.  Only the lowest quartile of
        # the rest shape receives directional supervision.
        floor_up = rotation[..., :, 2]
        floor_height = torch.einsum("bni,bti->btn", reference_shape, floor_up)
        valid_height = torch.where(mask, floor_height, torch.inf)
        low = valid_height.amin(-1, keepdim=True)
        high = torch.where(mask, floor_height, -torch.inf).amax(-1, keepdim=True)
        contact_band = mask & (floor_height <= low + 0.25 * (high - low).clamp_min(1e-6))
        top_band = mask & (floor_height >= high - 0.25 * (high - low).clamp_min(1e-6))

        radial = F.normalize(reference_shape, dim=-1, eps=1e-8)
        inward = -radial[:, None].expand_as(predicted)
        outward = radial[:, None].expand_as(predicted)
        predicted_direction = F.normalize(predicted, dim=-1, eps=1e-8)
        deformation_velocity = predicted[:, 1:] - predicted[:, :-1]
        velocity_direction = F.normalize(deformation_velocity, dim=-1, eps=1e-8)
        envelope_delta = envelope[:, 1:] - envelope[:, :-1]

        rising = torch.cat((torch.zeros_like(envelope[:, :1]), envelope_delta), 1) > 1e-4
        compression_mask = contact_band & rising[..., None]
        compression_error = 1 - (predicted_direction * inward).sum(-1)
        compression = (
            compression_error * compression_mask
        ).sum() / compression_mask.sum().clamp_min(1)

        falling = envelope_delta < -1e-4
        restoration_mask = (
            contact_band[:, 1:] & contact_band[:, :-1] & falling[..., None]
        )
        restoration_error = 1 - (velocity_direction * outward[:, 1:]).sum(-1)
        restoration = (
            restoration_error * restoration_mask
        ).sum() / restoration_mask.sum().clamp_min(1)

        # Pre-impact is strictly before the first non-trivial envelope frame;
        # the terminal term separately handles incomplete restoration.
        preimpact_mask = torch.zeros_like(envelope, dtype=torch.bool)
        for batch_index in range(envelope.shape[0]):
            active = torch.where(envelope[batch_index] >= 0.05)[0]
            onset = int(active[0]) if len(active) else envelope.shape[1]
            preimpact_mask[batch_index, :onset] = True
        preimpact_loss = (
            normalized_magnitude.square() * preimpact_mask
        ).sum() / preimpact_mask.sum().clamp_min(1)
        if conditional_terminal:
            restored = envelope[:, -1] < 0.05
            terminal = (
                normalized_magnitude[:, -1].square() * restored
            ).sum() / restored.sum().clamp_min(1)
        else:
            terminal = normalized_magnitude[:, -1].square().mean()

        if contact_energy_min_fraction is not None:
            if not 0 < contact_energy_min_fraction < 1:
                raise ValueError("contact energy fraction must lie in (0, 1)")
            active = rising[..., None] & mask
            point_energy = predicted.square().sum(-1)
            band_energy = (point_energy * contact_band * active).sum()
            total_energy = (point_energy * active).sum().clamp_min(1e-12)
            energy_share = band_energy / total_energy
            contact_energy_fraction = energy_share.detach()
            contact_energy_share = F.relu(
                predicted.new_tensor(contact_energy_min_fraction) - energy_share
            ).square()

        if top_lift_fraction is not None:
            if not 0 < top_lift_fraction < 1:
                raise ValueError("top lift fraction must lie in (0, 1)")
            normalized_up = (
                predicted * floor_up[:, :, None]
            ).sum(-1) / (peak_fraction * radius)[:, None, None].clamp_min(1e-8)
            top_count = top_band.sum(-1).clamp_min(1)
            top_up = (normalized_up * top_band).sum(-1) / top_count
            frame = torch.arange(
                envelope.shape[1], device=envelope.device,
            )[None]
            compression_phase = (
                rising & (envelope >= 0.05)
                if multi_bounce else
                (frame <= causal_peak[:, None]) & (envelope >= 0.05)
            )
            target_top_up = top_lift_fraction * envelope
            top_lift = F.smooth_l1_loss(
                top_up[compression_phase], target_top_up[compression_phase],
                beta=0.05,
            ) if compression_phase.any() else zero

        if top_stability_margin is not None:
            if top_stability_margin < 0:
                raise ValueError("top stability margin must be non-negative")
            normalized_up = (
                predicted * floor_up[:, :, None]
            ).sum(-1) / (peak_fraction * radius)[:, None, None].clamp_min(1e-8)
            top_up = (normalized_up * top_band).sum(-1) / top_band.sum(-1).clamp_min(1)
            bottom_up = (
                normalized_up * contact_band
            ).sum(-1) / contact_band.sum(-1).clamp_min(1)
            frame = torch.arange(envelope.shape[1], device=envelope.device)[None]
            compression_phase = (
                rising & (envelope >= 0.05)
                if multi_bounce else
                (frame <= causal_peak[:, None]) & (envelope >= 0.05)
            )
            allowed_gap = top_stability_margin * envelope
            violation = F.relu(bottom_up - top_up - allowed_gap)
            top_stability = (
                violation[compression_phase].square().mean()
                if compression_phase.any() else zero
            )

        if top_no_down_tolerance is not None:
            if top_no_down_tolerance < 0:
                raise ValueError("top no-down tolerance must be non-negative")
            normalized_up = (
                predicted * floor_up[:, :, None]
            ).sum(-1) / (peak_fraction * radius)[:, None, None].clamp_min(1e-8)
            top_up = (normalized_up * top_band).sum(-1) / top_band.sum(-1).clamp_min(1)
            frame = torch.arange(envelope.shape[1], device=envelope.device)[None]
            compression_phase = (
                rising & (envelope >= 0.05)
                if multi_bounce else
                (frame <= causal_peak[:, None]) & (envelope >= 0.05)
            )
            tolerated_downward = top_no_down_tolerance * envelope
            violation = F.relu(-top_up - tolerated_downward)
            top_no_down = (
                violation[compression_phase].square().mean()
                if compression_phase.any() else zero
            )

        # Cap expansion rather than compression.  Local graph edges prevent
        # shear/stretch and the radial term prevents whole-shape overshoot.
        reference = reference_shape[:, None].expand_as(predicted)
        deformed = reference + predicted
        rest_flat = reference.reshape(bt, predicted.shape[2], 3)
        deformed_flat = deformed.reshape(bt, predicted.shape[2], 3)
        rest_neighbours = gather_neighbours(rest_flat, indices)
        deformed_neighbours = gather_neighbours(deformed_flat, indices)
        rest_lengths = torch.linalg.vector_norm(
            rest_neighbours - rest_flat[:, :, None], dim=-1,
        ).clamp_min(1e-8)
        deformed_lengths = torch.linalg.vector_norm(
            deformed_neighbours - deformed_flat[:, :, None], dim=-1,
        )
        edge_tolerance = (
            expansion_tolerance if edge_expansion_tolerance is None
            else edge_expansion_tolerance
        )
        edge_expansion = F.relu(
            deformed_lengths / rest_lengths - (1 + edge_tolerance)
        ).square()
        edge_cap = (
            edge_expansion * valid_edges
        ).sum() / valid_edges.sum().clamp_min(1)
        if object_extent_cap:
            world_reference = torch.einsum(
                "btni,btij->btnj", reference, rotation,
            )
            world_deformed = torch.einsum(
                "btni,btij->btnj", deformed, rotation,
            )
            rest_min = torch.where(
                mask[..., None], world_reference, torch.inf,
            ).amin(2)
            rest_max = torch.where(
                mask[..., None], world_reference, -torch.inf,
            ).amax(2)
            deformed_min = torch.where(
                mask[..., None], world_deformed, torch.inf,
            ).amin(2)
            deformed_max = torch.where(
                mask[..., None], world_deformed, -torch.inf,
            ).amax(2)
            rest_extent = (rest_max - rest_min).clamp_min(1e-8)
            deformed_extent = deformed_max - deformed_min
            extent_cap = F.relu(
                deformed_extent / rest_extent - (1 + expansion_tolerance)
            ).square().mean()
            strain_cap = edge_cap + extent_cap
        else:
            rest_radius = torch.linalg.vector_norm(reference, dim=-1).clamp_min(1e-8)
            deformed_radius = torch.linalg.vector_norm(deformed, dim=-1)
            radial_expansion = F.relu(
                deformed_radius / rest_radius - (1 + expansion_tolerance)
            ).square()
            radial_cap = (
                radial_expansion * mask
            ).sum() / mask.sum().clamp_min(1)
            strain_cap = edge_cap + radial_cap

        total = (
            envelope_loss + peak_band
            + 0.5 * compression + 0.5 * restoration
            + 0.5 * preimpact_loss + 0.25 * terminal
            + temporal_weight * temporal + spatial_weight * spatial
            + 0.1 * strain_cap + 0.25 * contact_energy_share
            + 0.5 * top_lift
            + 0.1 * top_stability
            + 0.1 * top_no_down
        )
    else:
        total = envelope_loss + temporal_weight * temporal + spatial_weight * spatial
    return CausalEnvelopeLoss(
        total, envelope_loss, temporal, spatial, magnitude.amax(-1).mean(),
        peak_timing, correlation, precontact_magnitude, peak_band, compression,
        restoration, preimpact_loss, terminal, strain_cap, contact_energy_share,
        contact_energy_fraction, top_lift, top_stability, top_no_down,
        bounce_count.mean(), secondary_bounce_scale.mean(),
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
