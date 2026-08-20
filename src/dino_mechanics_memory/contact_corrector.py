from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class ContactCorrectionOutput:
    com: Tensor
    position: Tensor
    contact_strength: Tensor
    minimum_distance: Tensor
    correction: Tensor


def point_plane_distance(
    position: Tensor, boundary_point: Tensor, boundary_normal: Tensor,
) -> Tensor:
    """Signed point-to-plane distance for [...,N,3] and [B,M,3]."""
    normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
    boundary_shape = (
        boundary_point.shape[0], *([1] * (position.ndim - 2)),
        boundary_point.shape[1], boundary_point.shape[2],
    )
    relative = position[..., None, :] - boundary_point.view(boundary_shape)
    expanded_normal = normal.view(
        normal.shape[0], *([1] * (position.ndim - 2)),
        normal.shape[1], normal.shape[2],
    )
    return (relative * expanded_normal).sum(-1)


class GaussianContactRigidCorrector(nn.Module):
    """Contact-local recurrent correction of a frozen rigid trajectory proposal.

    The learned state changes COM velocity only. Rotation remains the frozen
    weighted-Kabsch proposal, and an explicit plane projection guarantees that
    the reconstructed rigid body is not left behind a valid boundary plane.
    """

    contract_version = "gaussian_contact_rigid_corrector_v1"

    def __init__(self, physical_dim: int = 128, hidden_dim: int = 96, sigma=0.08):
        super().__init__()
        self.sigma = float(sigma)
        # physical context + contact strength/distance + normal/contact arm +
        # proposal/current velocity + normalized time
        feature_dim = physical_dim + 2 + 3 + 3 + 3 + 3 + 1
        self.input = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_dim), nn.SiLU(),
        )
        self.recurrent = nn.GRUCell(hidden_dim, hidden_dim)
        self.velocity_delta = nn.Linear(hidden_dim, 3)
        self.activation = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.velocity_delta.weight)
        nn.init.zeros_(self.velocity_delta.bias)
        nn.init.zeros_(self.activation.weight)
        nn.init.constant_(self.activation.bias, -2.0)

    @staticmethod
    def _project(
        com: Tensor, rotation: Tensor, reference_shape: Tensor,
        point_mask: Tensor, boundary_point: Tensor, boundary_normal: Tensor,
        boundary_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
        rotated = torch.einsum("bni,bij->bnj", reference_shape, rotation)
        position = com[:, None] + rotated
        distance = point_plane_distance(position, boundary_point, normal)
        valid = point_mask[:, :, None] & boundary_mask[:, None, :]
        minimum = distance.masked_fill(~valid, torch.inf).amin(1)
        depth = torch.relu(-minimum).masked_fill(~boundary_mask, 0.0)
        # Simultaneously resolving active planes is permutation invariant and
        # is exact for the common single-floor case.
        projection = (depth[..., None] * normal).sum(1)
        com = com + projection
        position = com[:, None] + rotated
        final_distance = point_plane_distance(position, boundary_point, normal)
        final_minimum = final_distance.masked_fill(~valid, torch.inf).amin((1, 2))
        return com, position, final_minimum

    def forward(
        self, proposal_com: Tensor, proposal_rotation: Tensor,
        reference_shape: Tensor, physical_hidden: Tensor, point_mask: Tensor,
        radius: Tensor, observed_com: Tensor, boundary_point: Tensor,
        boundary_normal: Tensor, boundary_mask: Tensor | None = None,
        boundary_velocity: Tensor | None = None,
    ) -> ContactCorrectionOutput:
        # Reserved for moving-plane contact. The current MVP datasets contain
        # static boundaries, but accepting the complete boundary contract keeps
        # this module compatible with model_inputs/floor_as_boundary.
        del boundary_velocity
        if boundary_mask is None:
            boundary_mask = torch.ones(
                boundary_point.shape[:2], dtype=torch.bool,
                device=boundary_point.device,
            )
        batch, frames = proposal_com.shape[:2]
        normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
        hidden = proposal_com.new_zeros(batch, self.recurrent.hidden_size)
        previous_com = observed_com
        previous_velocity = proposal_com[:, 0] - observed_com
        previous_proposal = observed_com
        outputs, strengths, minima, corrections = [], [], [], []

        for frame in range(frames):
            proposal_velocity = proposal_com[:, frame] - previous_proposal
            rotated = torch.einsum(
                "bni,bij->bnj", reference_shape, proposal_rotation[:, frame],
            )
            candidate_points = previous_com[:, None] + proposal_velocity[:, None] + rotated
            distance = point_plane_distance(candidate_points, boundary_point, normal)
            valid = point_mask[:, :, None] & boundary_mask[:, None, :]
            distance = distance.masked_fill(~valid, torch.inf)
            normalized = distance / radius[:, None, None]
            gaussian = torch.exp(-0.5 * (normalized.clamp_min(0) / self.sigma).square())
            gaussian = torch.where(normalized < 0, torch.ones_like(gaussian), gaussian)
            gaussian = gaussian.masked_fill(~valid, 0.0)
            incoming = torch.einsum("bi,bmi->bm", proposal_velocity, normal)
            approach = torch.sigmoid(-incoming / (0.02 * radius[:, None]).clamp_min(1e-6))
            weight = gaussian * approach[:, None]
            strength = weight.amax((1, 2))
            flat = weight.reshape(batch, -1)
            flat_index = flat.argmax(1)
            boundary_index = flat_index.remainder(boundary_point.shape[1])
            point_index = torch.div(flat_index, boundary_point.shape[1], rounding_mode="floor")
            selected_normal = normal[torch.arange(batch, device=normal.device), boundary_index]
            selected_point = candidate_points[
                torch.arange(batch, device=normal.device), point_index,
            ]
            contact_arm = (selected_point - previous_com) / radius[:, None]
            minimum = normalized.amin((1, 2))
            pooled = (physical_hidden[:, frame] * point_mask[..., None]).sum(1)
            pooled = pooled / point_mask.sum(1, keepdim=True).clamp_min(1)
            feature = torch.cat((
                pooled, strength[:, None], minimum[:, None].clamp(-1, 2),
                selected_normal, contact_arm,
                proposal_velocity / radius[:, None],
                previous_velocity / radius[:, None],
                proposal_com.new_full((batch, 1), frame / max(frames - 1, 1)),
            ), -1)
            hidden = self.recurrent(self.input(feature), hidden)
            gate = strength[:, None] * torch.sigmoid(self.activation(hidden))
            delta = 0.25 * radius[:, None] * torch.tanh(self.velocity_delta(hidden))
            velocity = proposal_velocity + gate * delta
            raw_com = previous_com + velocity
            corrected_com, position, projected_minimum = self._project(
                raw_com, proposal_rotation[:, frame], reference_shape,
                point_mask, boundary_point, normal, boundary_mask,
            )
            outputs.append(corrected_com)
            strengths.append(strength)
            minima.append(projected_minimum / radius)
            corrections.append(corrected_com - proposal_com[:, frame])
            previous_velocity = corrected_com - previous_com
            previous_com = corrected_com
            previous_proposal = proposal_com[:, frame]

        com = torch.stack(outputs, 1)
        position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", reference_shape, proposal_rotation,
        )
        return ContactCorrectionOutput(
            com, position, torch.stack(strengths, 1),
            torch.stack(minima, 1), torch.stack(corrections, 1),
        )


@dataclass
class ContactCorrectorLoss:
    total: Tensor
    post_contact: Tensor
    penetration: Tensor
    contact_gap: Tensor
    pre_contact_change: Tensor
    velocity_match: Tensor
    rest_velocity: Tensor
    tangential_rest_velocity: Tensor
    terminal_drift: Tensor


def contact_corrector_loss(
    output: ContactCorrectionOutput, target: Tensor, target_mask: Tensor,
    proposal_com: Tensor, radius: Tensor, boundary_point: Tensor,
    boundary_normal: Tensor, boundary_mask: Tensor, contact_fraction=0.02,
    observed_com: Tensor | None = None, rest_speed_fraction=0.01,
    velocity_match_weight=0.5, rest_velocity_weight=2.0,
    tangential_rest_weight=0.0, terminal_drift_weight=0.0,
    robust_persistent_rest=False,
) -> ContactCorrectorLoss:
    target_distance = point_plane_distance(target, boundary_point, boundary_normal)
    valid = target_mask[..., None] & boundary_mask[:, None, None]
    target_minimum = target_distance.masked_fill(~valid, torch.inf).amin((2, 3))
    target_contact = target_minimum <= contact_fraction * radius[:, None]
    # From first ground-truth contact onward; samples without contact contribute
    # no post-contact fitting term but still retain the correction regularizer.
    occurred = target_contact.to(torch.int64).cumsum(1).gt(0)
    frame_valid = target_mask.any(2)
    post_valid = occurred & frame_valid
    com_target = (target * target_mask[..., None]).sum(2) / target_mask.sum(2, keepdim=True).clamp_min(1)
    post_error = F.smooth_l1_loss(
        (output.com - com_target) / radius[:, None, None],
        torch.zeros_like(output.com), reduction="none", beta=0.02,
    ).sum(-1)
    post_contact = (post_error * post_valid).sum() / post_valid.sum().clamp_min(1)
    penetration = torch.relu(-output.minimum_distance).square().mean()
    gap = torch.relu(output.minimum_distance - contact_fraction)
    contact_gap = (gap.square() * target_contact).sum() / target_contact.sum().clamp_min(1)
    change = ((output.com - proposal_com) / radius[:, None, None]).square().sum(-1)
    pre = (~occurred) & frame_valid
    pre_contact_change = (change * pre).sum() / pre.sum().clamp_min(1)
    target_previous = torch.cat((
        (observed_com if observed_com is not None else com_target[:, :1].squeeze(1))[:, None],
        com_target[:, :-1],
    ), 1)
    output_previous = torch.cat((
        (observed_com if observed_com is not None else output.com[:, :1].squeeze(1))[:, None],
        output.com[:, :-1],
    ), 1)
    target_velocity = (com_target - target_previous) / radius[:, None, None]
    output_velocity = (output.com - output_previous) / radius[:, None, None]
    velocity_error = F.smooth_l1_loss(
        output_velocity, target_velocity, reduction="none", beta=0.01,
    ).sum(-1)
    velocity_match = (velocity_error * post_valid).sum() / post_valid.sum().clamp_min(1)
    target_speed = torch.linalg.vector_norm(target_velocity, dim=-1)
    rest_contact = occurred if robust_persistent_rest else target_contact
    rest = rest_contact & frame_valid & (target_speed <= rest_speed_fraction)
    if robust_persistent_rest:
        rest_error = F.smooth_l1_loss(
            output_velocity, torch.zeros_like(output_velocity),
            reduction="none", beta=0.005,
        ).sum(-1)
    else:
        rest_error = output_velocity.square().sum(-1)
    rest_velocity = (rest_error * rest).sum() / rest.sum().clamp_min(1)
    target_plane_minimum = target_distance.masked_fill(
        ~valid, torch.inf,
    ).amin(2)
    closest_plane = target_plane_minimum.argmin(-1)
    normals = F.normalize(boundary_normal, dim=-1, eps=1e-8)
    selected_normal = torch.gather(
        normals[:, None].expand(-1, target.shape[1], -1, -1), 2,
        closest_plane[..., None, None].expand(-1, -1, 1, 3),
    ).squeeze(2)
    normal_speed = (output_velocity * selected_normal).sum(-1, keepdim=True)
    tangential_velocity = output_velocity - normal_speed * selected_normal
    tangent_error = F.smooth_l1_loss(
        tangential_velocity, torch.zeros_like(tangential_velocity),
        reduction="none", beta=0.005,
    ).sum(-1)
    tangential_rest_velocity = (
        (tangent_error * rest).sum() / rest.sum().clamp_min(1)
    )
    late_start = max(output.com.shape[1] - 12, 0)
    output_late_delta = (
        output.com - output.com[:, late_start:late_start + 1]
    ) / radius[:, None, None]
    target_late_delta = (
        com_target - com_target[:, late_start:late_start + 1]
    ) / radius[:, None, None]
    drift_error = F.smooth_l1_loss(
        output_late_delta, target_late_delta, reduction="none", beta=0.005,
    ).sum(-1)
    late_mask = rest & (
        torch.arange(rest.shape[1], device=rest.device)[None] >= late_start
    )
    terminal_drift = (
        (drift_error * late_mask).sum() / late_mask.sum().clamp_min(1)
    )
    total = (
        post_contact + 10.0 * penetration + 5.0 * contact_gap
        + 0.25 * pre_contact_change
        + velocity_match_weight * velocity_match
        + rest_velocity_weight * rest_velocity
        + tangential_rest_weight * tangential_rest_velocity
        + terminal_drift_weight * terminal_drift
    )
    return ContactCorrectorLoss(
        total, post_contact, penetration, contact_gap, pre_contact_change,
        velocity_match, rest_velocity, tangential_rest_velocity, terminal_drift,
    )


def axis_angle_rotation(vector: Tensor) -> Tensor:
    """Differentiable SO(3) exponential map with a finite identity gradient.

    Rodrigues is written directly in terms of the rotation-vector matrix K,
    avoiding axis normalization at zero. Taylor branches keep sin(a)/a and
    (1-cos(a))/a² differentiable around the identity.
    """
    angle_squared = vector.square().sum(-1, keepdim=True)
    angle = torch.sqrt(angle_squared.clamp_min(1e-16))
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew_vector = torch.stack((
        zero, -z, y, z, zero, -x, -y, x, zero,
    ), -1).reshape(*vector.shape[:-1], 3, 3)
    identity = torch.eye(3, dtype=vector.dtype, device=vector.device)
    identity = identity.expand(*vector.shape[:-1], 3, 3)
    small = angle_squared < 1e-6
    sinc = torch.where(
        small,
        1 - angle_squared / 6 + angle_squared.square() / 120,
        torch.sin(angle) / angle.clamp_min(1e-8),
    )
    cosc = torch.where(
        small,
        0.5 - angle_squared / 24 + angle_squared.square() / 720,
        (1 - torch.cos(angle)) / angle_squared.clamp_min(1e-16),
    )
    return (
        identity + sinc[..., None] * skew_vector
        + cosc[..., None] * (skew_vector @ skew_vector)
    )


@dataclass
class AngularContactOutput:
    com: Tensor
    rotation: Tensor
    position: Tensor
    contact_strength: Tensor
    minimum_distance: Tensor
    angular_correction: Tensor


class GaussianAngularContactCorrector(nn.Module):
    """Contact-local rotation residual over a frozen linear corrector."""

    contract_version = "gaussian_angular_contact_corrector_v1"

    def __init__(self, physical_dim=128, hidden_dim=96, sigma=0.08, max_angle=1.5708):
        super().__init__()
        self.sigma = float(sigma)
        self.max_angle = float(max_angle)
        # context + strength/distance + normal/arm/torque + proposal rotation 6D + time
        feature_dim = physical_dim + 2 + 3 + 3 + 3 + 6 + 1
        self.input = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_dim), nn.SiLU(),
        )
        self.recurrent = nn.GRUCell(hidden_dim, hidden_dim)
        self.axis_angle = nn.Linear(hidden_dim, 3)
        self.activation = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.axis_angle.weight)
        nn.init.zeros_(self.axis_angle.bias)
        nn.init.zeros_(self.activation.weight)
        nn.init.constant_(self.activation.bias, -2.0)

    def forward(
        self, corrected_com: Tensor, proposal_rotation: Tensor,
        reference_shape: Tensor, physical_hidden: Tensor, point_mask: Tensor,
        radius: Tensor, boundary_point: Tensor, boundary_normal: Tensor,
        boundary_mask: Tensor | None = None,
        boundary_velocity: Tensor | None = None,
    ) -> AngularContactOutput:
        del boundary_velocity
        if boundary_mask is None:
            boundary_mask = torch.ones(
                boundary_point.shape[:2], dtype=torch.bool,
                device=boundary_point.device,
            )
        batch, frames = corrected_com.shape[:2]
        normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
        hidden = corrected_com.new_zeros(batch, self.recurrent.hidden_size)
        rotations, coms, positions, strengths, minima, corrections = [], [], [], [], [], []
        batch_index = torch.arange(batch, device=corrected_com.device)
        for frame in range(frames):
            proposal_points = corrected_com[:, frame, None] + torch.einsum(
                "bni,bij->bnj", reference_shape, proposal_rotation[:, frame],
            )
            distance = point_plane_distance(proposal_points, boundary_point, normal)
            valid = point_mask[:, :, None] & boundary_mask[:, None]
            normalized = distance.masked_fill(~valid, torch.inf) / radius[:, None, None]
            gaussian = torch.exp(-0.5 * (normalized.clamp_min(0) / self.sigma).square())
            gaussian = torch.where(normalized < 0, torch.ones_like(gaussian), gaussian)
            weight = gaussian.masked_fill(~valid, 0.0)
            strength = weight.amax((1, 2))
            flat_index = weight.reshape(batch, -1).argmax(1)
            boundary_index = flat_index.remainder(boundary_point.shape[1])
            point_index = torch.div(flat_index, boundary_point.shape[1], rounding_mode="floor")
            selected_normal = normal[batch_index, boundary_index]
            selected_point = proposal_points[batch_index, point_index]
            arm = (selected_point - corrected_com[:, frame]) / radius[:, None]
            torque = torch.linalg.cross(arm, selected_normal, dim=-1)
            pooled = (physical_hidden[:, frame] * point_mask[..., None]).sum(1)
            pooled = pooled / point_mask.sum(1, keepdim=True).clamp_min(1)
            rotation_6d = proposal_rotation[:, frame, :2].reshape(batch, 6)
            feature = torch.cat((
                pooled, strength[:, None], normalized.amin((1, 2))[:, None].clamp(-1, 2),
                selected_normal, arm, torque, rotation_6d,
                corrected_com.new_full((batch, 1), frame / max(frames - 1, 1)),
            ), -1)
            hidden = self.recurrent(self.input(feature), hidden)
            gate = strength[:, None] * torch.sigmoid(self.activation(hidden))
            correction = gate * self.max_angle * torch.tanh(self.axis_angle(hidden))
            rotation = proposal_rotation[:, frame] @ axis_angle_rotation(correction)
            com, position, minimum = GaussianContactRigidCorrector._project(
                corrected_com[:, frame], rotation, reference_shape, point_mask,
                boundary_point, normal, boundary_mask,
            )
            rotations.append(rotation)
            coms.append(com)
            positions.append(position)
            strengths.append(strength)
            minima.append(minimum / radius)
            corrections.append(correction)
        return AngularContactOutput(
            torch.stack(coms, 1), torch.stack(rotations, 1),
            torch.stack(positions, 1), torch.stack(strengths, 1),
            torch.stack(minima, 1), torch.stack(corrections, 1),
        )


@dataclass
class AngularContactLoss:
    total: Tensor
    post_rotation: Tensor
    late_rotation: Tensor
    post_points: Tensor
    pre_contact_change: Tensor
    support_gap: Tensor
    projection_shift: Tensor


def angular_contact_loss(
    output: AngularContactOutput, target_rotation: Tensor,
    target_position: Tensor, target_mask: Tensor, valid_rotation: Tensor,
    proposal_rotation: Tensor, radius: Tensor, boundary_point: Tensor,
    boundary_normal: Tensor, boundary_mask: Tensor, contact_fraction=0.02,
    corrected_com: Tensor | None = None,
) -> AngularContactLoss:
    from .canonical_geometry import rotation_geodesic

    target_distance = point_plane_distance(target_position, boundary_point, boundary_normal)
    valid_boundary = target_mask[..., None] & boundary_mask[:, None, None]
    target_minimum = target_distance.masked_fill(~valid_boundary, torch.inf).amin((2, 3))
    contact = target_minimum <= contact_fraction * radius[:, None]
    occurred = contact.long().cumsum(1).gt(0)
    valid = valid_rotation & target_mask.any(2)
    post = occurred & valid
    angle = rotation_geodesic(output.rotation, target_rotation) / torch.pi
    post_rotation = (angle * post).sum() / post.sum().clamp_min(1)
    late = post & (
        torch.arange(post.shape[1], device=post.device)[None] >= max(post.shape[1] - 12, 0)
    )
    late_rotation = (angle * late).sum() / late.sum().clamp_min(1)
    point_error = torch.linalg.vector_norm(output.position - target_position, dim=-1) / radius[:, None, None]
    post_points = (point_error * target_mask * occurred[..., None]).sum()
    post_points = post_points / (target_mask * occurred[..., None]).sum().clamp_min(1)
    proposal_change = rotation_geodesic(output.rotation, proposal_rotation) / torch.pi
    pre = (~occurred) & valid
    pre_contact_change = (proposal_change * pre).sum() / pre.sum().clamp_min(1)
    gap = torch.relu(output.minimum_distance - contact_fraction).square()
    support_gap = (gap * contact).sum() / contact.sum().clamp_min(1)
    if corrected_com is None:
        projection_shift = output.com.new_zeros(())
    else:
        shift = ((output.com - corrected_com) / radius[:, None, None]).square().sum(-1)
        projection_shift = (shift * contact).sum() / contact.sum().clamp_min(1)
    total = (
        post_rotation + 0.5 * late_rotation + 0.75 * post_points
        + 0.5 * pre_contact_change + 5.0 * support_gap
        + 0.5 * projection_shift
    )
    return AngularContactLoss(
        total, post_rotation, late_rotation, post_points, pre_contact_change,
        support_gap, projection_shift,
    )
