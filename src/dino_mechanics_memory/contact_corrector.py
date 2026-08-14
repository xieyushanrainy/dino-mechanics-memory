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


def contact_corrector_loss(
    output: ContactCorrectionOutput, target: Tensor, target_mask: Tensor,
    proposal_com: Tensor, radius: Tensor, boundary_point: Tensor,
    boundary_normal: Tensor, boundary_mask: Tensor, contact_fraction=0.02,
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
    total = post_contact + 10.0 * penetration + 5.0 * contact_gap + 0.25 * pre_contact_change
    return ContactCorrectorLoss(total, post_contact, penetration, contact_gap, pre_contact_change)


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


def angular_contact_loss(
    output: AngularContactOutput, target_rotation: Tensor,
    target_position: Tensor, target_mask: Tensor, valid_rotation: Tensor,
    proposal_rotation: Tensor, radius: Tensor, boundary_point: Tensor,
    boundary_normal: Tensor, boundary_mask: Tensor, contact_fraction=0.02,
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
    total = post_rotation + 0.5 * late_rotation + 0.25 * post_points + 0.5 * pre_contact_change
    return AngularContactLoss(total, post_rotation, late_rotation, post_points, pre_contact_change)


@dataclass
class JointContactOutput:
    com: Tensor
    rotation: Tensor
    position: Tensor
    contact_strength: Tensor
    minimum_distance: Tensor
    linear_correction: Tensor
    angular_correction: Tensor


class JointGaussianContactStateCorrector(nn.Module):
    """One recurrent contact state jointly updating translation and rotation."""

    contract_version = "joint_gaussian_contact_state_corrector_v1"

    def __init__(self, physical_dim=128, hidden_dim=128, sigma=0.08, max_angle=0.35):
        super().__init__()
        self.sigma = float(sigma)
        self.max_angle = float(max_angle)
        # context + strength/distance + normal/arm/torque + proposal/current
        # linear velocity + proposal rotation 6D + previous angular residual + time
        feature_dim = physical_dim + 2 + 3 + 3 + 3 + 3 + 3 + 6 + 3 + 1
        self.input = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_dim), nn.SiLU(),
        )
        self.recurrent = nn.GRUCell(hidden_dim, hidden_dim)
        self.linear_delta = nn.Linear(hidden_dim, 3)
        self.angular_delta = nn.Linear(hidden_dim, 3)
        self.activation = nn.Linear(hidden_dim, 1)
        for head in (self.linear_delta, self.angular_delta, self.activation):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.activation.bias, -2.0)

    def forward(
        self, proposal_com: Tensor, proposal_rotation: Tensor,
        reference_shape: Tensor, physical_hidden: Tensor, point_mask: Tensor,
        radius: Tensor, observed_com: Tensor, boundary_point: Tensor,
        boundary_normal: Tensor, boundary_mask: Tensor | None = None,
        boundary_velocity: Tensor | None = None,
    ) -> JointContactOutput:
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
        previous_angular = proposal_com.new_zeros(batch, 3)
        batch_index = torch.arange(batch, device=proposal_com.device)
        coms, rotations, positions = [], [], []
        strengths, minima, linear_changes, angular_changes = [], [], [], []

        for frame in range(frames):
            proposal_velocity = proposal_com[:, frame] - previous_proposal
            proposal_points = previous_com[:, None] + proposal_velocity[:, None] + torch.einsum(
                "bni,bij->bnj", reference_shape, proposal_rotation[:, frame],
            )
            distance = point_plane_distance(proposal_points, boundary_point, normal)
            valid = point_mask[:, :, None] & boundary_mask[:, None]
            normalized = distance.masked_fill(~valid, torch.inf) / radius[:, None, None]
            gaussian = torch.exp(-0.5 * (normalized.clamp_min(0) / self.sigma).square())
            gaussian = torch.where(normalized < 0, torch.ones_like(gaussian), gaussian)
            incoming = torch.einsum("bi,bmi->bm", proposal_velocity, normal)
            approach = torch.sigmoid(-incoming / (0.02 * radius[:, None]).clamp_min(1e-6))
            weight = (gaussian * approach[:, None]).masked_fill(~valid, 0.0)
            strength = weight.amax((1, 2))
            flat_index = weight.reshape(batch, -1).argmax(1)
            boundary_index = flat_index.remainder(boundary_point.shape[1])
            point_index = torch.div(flat_index, boundary_point.shape[1], rounding_mode="floor")
            selected_normal = normal[batch_index, boundary_index]
            selected_point = proposal_points[batch_index, point_index]
            arm = (selected_point - previous_com) / radius[:, None]
            torque = torch.linalg.cross(arm, selected_normal, dim=-1)
            pooled = (physical_hidden[:, frame] * point_mask[..., None]).sum(1)
            pooled = pooled / point_mask.sum(1, keepdim=True).clamp_min(1)
            feature = torch.cat((
                pooled, strength[:, None], normalized.amin((1, 2))[:, None].clamp(-1, 2),
                selected_normal, arm, torque,
                proposal_velocity / radius[:, None], previous_velocity / radius[:, None],
                proposal_rotation[:, frame, :2].reshape(batch, 6), previous_angular,
                proposal_com.new_full((batch, 1), frame / max(frames - 1, 1)),
            ), -1)
            hidden = self.recurrent(self.input(feature), hidden)
            gate = strength[:, None] * torch.sigmoid(self.activation(hidden))
            linear_delta = gate * 0.25 * radius[:, None] * torch.tanh(self.linear_delta(hidden))
            angular_delta = gate * self.max_angle * torch.tanh(self.angular_delta(hidden))
            velocity = proposal_velocity + linear_delta
            rotation = proposal_rotation[:, frame] @ axis_angle_rotation(angular_delta)
            com, position, minimum = GaussianContactRigidCorrector._project(
                previous_com + velocity, rotation, reference_shape, point_mask,
                boundary_point, normal, boundary_mask,
            )
            coms.append(com); rotations.append(rotation); positions.append(position)
            strengths.append(strength); minima.append(minimum / radius)
            linear_changes.append(com - proposal_com[:, frame]); angular_changes.append(angular_delta)
            previous_velocity = com - previous_com
            previous_com = com
            previous_proposal = proposal_com[:, frame]
            previous_angular = angular_delta
        return JointContactOutput(
            torch.stack(coms, 1), torch.stack(rotations, 1), torch.stack(positions, 1),
            torch.stack(strengths, 1), torch.stack(minima, 1),
            torch.stack(linear_changes, 1), torch.stack(angular_changes, 1),
        )


@dataclass
class JointContactLoss:
    total: Tensor
    post_com: Tensor
    post_rotation: Tensor
    late_rotation: Tensor
    post_points: Tensor
    contact_gap: Tensor
    pre_change: Tensor


def joint_contact_loss(
    output: JointContactOutput, target_com: Tensor, target_rotation: Tensor,
    target_position: Tensor, target_mask: Tensor, valid_rotation: Tensor,
    proposal_com: Tensor, proposal_rotation: Tensor, radius: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
    contact_fraction=0.02,
) -> JointContactLoss:
    from .canonical_geometry import rotation_geodesic
    target_distance = point_plane_distance(target_position, boundary_point, boundary_normal)
    boundary_valid = target_mask[..., None] & boundary_mask[:, None, None]
    target_minimum = target_distance.masked_fill(~boundary_valid, torch.inf).amin((2, 3))
    contact = target_minimum <= contact_fraction * radius[:, None]
    occurred = contact.long().cumsum(1).gt(0)
    frame_valid = target_mask.any(2)
    post = occurred & frame_valid
    post_rotation_valid = post & valid_rotation
    com_error = F.smooth_l1_loss(
        (output.com - target_com) / radius[:, None, None],
        torch.zeros_like(output.com), reduction="none", beta=0.02,
    ).sum(-1)
    post_com = (com_error * post).sum() / post.sum().clamp_min(1)
    angle = rotation_geodesic(output.rotation, target_rotation) / torch.pi
    post_rotation = (angle * post_rotation_valid).sum() / post_rotation_valid.sum().clamp_min(1)
    late = post_rotation_valid & (
        torch.arange(post.shape[1], device=post.device)[None] >= max(post.shape[1] - 12, 0)
    )
    late_rotation = (angle * late).sum() / late.sum().clamp_min(1)
    point_error = torch.linalg.vector_norm(output.position - target_position, dim=-1) / radius[:, None, None]
    post_points = (point_error * target_mask * occurred[..., None]).sum()
    post_points = post_points / (target_mask * occurred[..., None]).sum().clamp_min(1)
    gap = torch.relu(output.minimum_distance - contact_fraction)
    contact_gap = (gap.square() * contact).sum() / contact.sum().clamp_min(1)
    linear_change = torch.linalg.vector_norm(output.com - proposal_com, dim=-1) / radius[:, None]
    angular_change = rotation_geodesic(output.rotation, proposal_rotation) / torch.pi
    pre = (~occurred) & frame_valid
    pre_change = ((linear_change + angular_change) * pre).sum() / pre.sum().clamp_min(1)
    total = (
        post_com + post_rotation + 0.5 * late_rotation + 0.25 * post_points
        + 5.0 * contact_gap + 0.5 * pre_change
    )
    return JointContactLoss(
        total, post_com, post_rotation, late_rotation, post_points,
        contact_gap, pre_change,
    )


@dataclass
class BalancedContactLoss:
    linear: Tensor
    angular: Tensor
    selection: Tensor
    post_com: Tensor
    post_points: Tensor
    contact_gap: Tensor
    post_rotation: Tensor
    relative_rotation: Tensor
    angular_rest: Tensor
    support_stability: Tensor
    pre_linear: Tensor
    pre_angular: Tensor


def balanced_contact_losses(
    output: JointContactOutput, target_com: Tensor, target_rotation: Tensor,
    target_position: Tensor, target_mask: Tensor, valid_rotation: Tensor,
    proposal_com: Tensor, proposal_rotation: Tensor, radius: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
    contact_fraction=0.02,
) -> BalancedContactLoss:
    """Separated linear/angular objectives for alternating optimization."""
    from .canonical_geometry import rotation_geodesic

    normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
    target_distance = point_plane_distance(target_position, boundary_point, normal)
    boundary_valid = target_mask[..., None] & boundary_mask[:, None, None]
    target_minimum = target_distance.masked_fill(~boundary_valid, torch.inf).amin((2, 3))
    contact = target_minimum <= contact_fraction * radius[:, None]
    occurred = contact.long().cumsum(1).gt(0)
    frame_valid = target_mask.any(2)
    post = occurred & frame_valid
    rotation_valid = post & valid_rotation

    com_error = F.smooth_l1_loss(
        (output.com - target_com) / radius[:, None, None],
        torch.zeros_like(output.com), reduction="none", beta=0.02,
    ).sum(-1)
    post_com = (com_error * post).sum() / post.sum().clamp_min(1)
    point_error = torch.linalg.vector_norm(
        output.position - target_position, dim=-1,
    ) / radius[:, None, None]
    post_points = (point_error * target_mask * occurred[..., None]).sum()
    post_points = post_points / (target_mask * occurred[..., None]).sum().clamp_min(1)
    gap = torch.relu(output.minimum_distance - contact_fraction)
    contact_gap = (gap.square() * contact).sum() / contact.sum().clamp_min(1)

    angle = rotation_geodesic(output.rotation, target_rotation) / torch.pi
    post_rotation = (angle * rotation_valid).sum() / rotation_valid.sum().clamp_min(1)
    if output.rotation.shape[1] > 1:
        predicted_step = output.rotation[:, :-1].transpose(-1, -2) @ output.rotation[:, 1:]
        target_step = target_rotation[:, :-1].transpose(-1, -2) @ target_rotation[:, 1:]
        step_valid = rotation_valid[:, :-1] & rotation_valid[:, 1:]
        relative_error = rotation_geodesic(predicted_step, target_step) / torch.pi
        relative_rotation = (
            (relative_error * step_valid).sum() / step_valid.sum().clamp_min(1)
        )
        predicted_speed = rotation_geodesic(
            output.rotation[:, :-1], output.rotation[:, 1:],
        ) / torch.pi
        target_speed = rotation_geodesic(
            target_rotation[:, :-1], target_rotation[:, 1:],
        )
        target_com_speed = torch.linalg.vector_norm(
            target_com[:, 1:] - target_com[:, :-1], dim=-1,
        ) / radius[:, None]
        settled = (
            contact[:, 1:] & contact[:, :-1] & step_valid
            & (target_speed < torch.deg2rad(target_speed.new_tensor(2.0)))
            & (target_com_speed < 0.01)
        )
        angular_rest = (
            (predicted_speed.square() * settled).sum()
            / settled.sum().clamp_min(1)
        )
    else:
        relative_rotation = post_rotation.new_zeros(())
        angular_rest = post_rotation.new_zeros(())

    # Differentiable support-disc approximation. A contact posture is unstable
    # when the projected COM lies outside the tangential spread of contact points.
    predicted_distance = point_plane_distance(output.position, boundary_point, normal)
    gaussian = torch.exp(
        -0.5 * (predicted_distance.clamp_min(0) / (0.04 * radius[:, None, None, None])).square()
    ).masked_fill(~boundary_valid, 0.0)
    weights = gaussian / gaussian.sum(2, keepdim=True).clamp_min(1e-6)
    contact_centre = (weights[..., None] * output.position[..., None, :]).sum(2)
    com_to_plane = output.com[:, :, None] - boundary_point[:, None]
    normal_offset = (com_to_plane * normal[:, None]).sum(-1, keepdim=True)
    projected_com = output.com[:, :, None] - normal_offset * normal[:, None]
    tangent = output.position[..., None, :] - contact_centre[:, :, None]
    tangent = tangent - (tangent * normal[:, None, None]).sum(-1, keepdim=True) * normal[:, None, None]
    support_radius = torch.sqrt(
        (weights * tangent.square().sum(-1)).sum(2).clamp_min(1e-8)
    )
    centre_gap = torch.linalg.vector_norm(projected_com - contact_centre, dim=-1)
    instability = torch.relu((centre_gap - support_radius) / radius[:, None, None])
    late = torch.arange(post.shape[1], device=post.device)[None, :] >= max(post.shape[1] - 12, 0)
    support_valid = contact[..., None] & boundary_mask[:, None] & late[..., None]
    support_stability = (
        (instability.square() * support_valid).sum()
        / support_valid.sum().clamp_min(1)
    )

    pre = (~occurred) & frame_valid
    linear_change = torch.linalg.vector_norm(
        output.com - proposal_com, dim=-1,
    ) / radius[:, None]
    angular_change = rotation_geodesic(output.rotation, proposal_rotation) / torch.pi
    pre_linear = (linear_change.square() * pre).sum() / pre.sum().clamp_min(1)
    pre_angular = (angular_change.square() * pre).sum() / pre.sum().clamp_min(1)

    linear = post_com + 0.25 * post_points + 5.0 * contact_gap + 0.5 * pre_linear
    angular = (
        post_rotation + 0.75 * relative_rotation + 2.0 * angular_rest
        + 0.5 * support_stability + 0.5 * pre_angular
    )
    # Fixed reporting/selection score; training itself alternates the two groups.
    selection = linear + angular
    return BalancedContactLoss(
        linear, angular, selection, post_com, post_points, contact_gap,
        post_rotation, relative_rotation, angular_rest, support_stability,
        pre_linear, pre_angular,
    )


def task_gradient_diagnostics(
    linear_loss: Tensor, angular_loss: Tensor,
    parameters: list[Tensor],
) -> dict[str, float]:
    """MVP-A gradient magnitude and conflict diagnostics on shared weights."""
    linear = torch.autograd.grad(
        linear_loss, parameters, retain_graph=True, allow_unused=True,
    )
    angular = torch.autograd.grad(
        angular_loss, parameters, retain_graph=True, allow_unused=True,
    )
    linear_flat = torch.cat([
        (torch.zeros_like(p) if g is None else g).reshape(-1)
        for p, g in zip(parameters, linear)
    ])
    angular_flat = torch.cat([
        (torch.zeros_like(p) if g is None else g).reshape(-1)
        for p, g in zip(parameters, angular)
    ])
    linear_norm = torch.linalg.vector_norm(linear_flat)
    angular_norm = torch.linalg.vector_norm(angular_flat)
    cosine = torch.dot(linear_flat, angular_flat) / (
        linear_norm * angular_norm
    ).clamp_min(1e-12)
    return {
        "linear_gradient_norm": float(linear_norm.detach().cpu()),
        "angular_gradient_norm": float(angular_norm.detach().cpu()),
        "linear_to_angular_ratio": float(
            (linear_norm / angular_norm.clamp_min(1e-12)).detach().cpu()
        ),
        "gradient_cosine": float(cosine.detach().cpu()),
        "gradient_conflict": float((cosine < 0).detach().cpu()),
    }
