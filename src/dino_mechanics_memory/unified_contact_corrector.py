from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .canonical_geometry import rotation_chordal, rotation_matrix_to_vector
from .contact_corrector import GaussianContactRigidCorrector, axis_angle_rotation, point_plane_distance


@dataclass
class UnifiedContactOutput:
    com: Tensor
    rotation: Tensor
    position: Tensor
    contact_strength: Tensor
    minimum_distance: Tensor
    velocity_correction: Tensor
    angular_correction: Tensor


class UnifiedSE3ContactCorrector(nn.Module):
    """Contact-local joint correction of translation and rotation.

    A shared recurrent contact state drives independent linear-velocity and
    axis-angle heads.  Evidence from the nearest active planes is pooled with
    shared weights, so plane order and wall identity do not affect the result.
    """

    contract_version = "unified_se3_contact_corrector_v1"

    def __init__(
        self, physical_dim: int = 128, hidden_dim: int = 96,
        sigma: float = 0.08, max_angle: float = 1.5708,
        boundary_top_k: int = 3,
    ):
        super().__init__()
        self.sigma = float(sigma)
        self.max_angle = float(max_angle)
        self.boundary_top_k = int(boundary_top_k)
        if self.boundary_top_k < 1:
            raise ValueError("boundary_top_k must be positive")
        # physical + contact strength/distance + normal/arm/torque +
        # proposal/current linear velocity + proposal rotation 6D +
        # proposal angular increment + normalized time
        feature_dim = physical_dim + 2 + 3 + 3 + 3 + 3 + 3 + 6 + 3 + 1
        self.input = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_dim), nn.SiLU(),
        )
        self.recurrent = nn.GRUCell(hidden_dim, hidden_dim)
        self.velocity_delta = nn.Linear(hidden_dim, 3)
        self.axis_angle = nn.Linear(hidden_dim, 3)
        self.linear_activation = nn.Linear(hidden_dim, 1)
        self.angular_activation = nn.Linear(hidden_dim, 1)
        for head in (self.velocity_delta, self.axis_angle):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        for head in (self.linear_activation, self.angular_activation):
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, -2.0)

    def forward(
        self, proposal_com: Tensor, proposal_rotation: Tensor,
        reference_shape: Tensor, physical_hidden: Tensor, point_mask: Tensor,
        radius: Tensor, observed_com: Tensor, boundary_point: Tensor,
        boundary_normal: Tensor, boundary_mask: Tensor | None = None,
        boundary_velocity: Tensor | None = None,
    ) -> UnifiedContactOutput:
        del boundary_velocity  # Current official boundaries are static.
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
        previous_proposal_com = observed_com
        previous_proposal_rotation = proposal_rotation[:, 0]
        batch_index = torch.arange(batch, device=proposal_com.device)
        outputs = ([], [], [], [], [], [], [])
        coms, rotations, positions, strengths, minima, velocity_deltas, angle_deltas = outputs

        for frame in range(frames):
            proposal_velocity = proposal_com[:, frame] - previous_proposal_com
            relative_rotation = previous_proposal_rotation.transpose(-1, -2) @ proposal_rotation[:, frame]
            proposal_omega = rotation_matrix_to_vector(relative_rotation)
            rotated_proposal = torch.einsum(
                "bni,bij->bnj", reference_shape, proposal_rotation[:, frame],
            )
            candidate = previous_com[:, None] + proposal_velocity[:, None] + rotated_proposal
            distance = point_plane_distance(candidate, boundary_point, normal)
            valid = point_mask[:, :, None] & boundary_mask[:, None, :]
            normalized = distance.masked_fill(~valid, torch.inf) / radius[:, None, None]
            gaussian = torch.exp(-0.5 * (normalized.clamp_min(0) / self.sigma).square())
            gaussian = torch.where(normalized < 0, torch.ones_like(gaussian), gaussian)
            incoming = torch.einsum("bi,bmi->bm", proposal_velocity, normal)
            approach = torch.sigmoid(-incoming / (0.02 * radius[:, None]).clamp_min(1e-6))
            point_weight = gaussian.masked_fill(~valid, 0.0) * approach[:, None, :]

            # Select the strongest point for each plane, then pool up to K
            # planes.  All operations are shared and permutation invariant.
            plane_weight, plane_point_index = point_weight.max(1)
            plane_weight = plane_weight.masked_fill(~boundary_mask, 0.0)
            k = min(self.boundary_top_k, plane_weight.shape[1])
            top_weight, top_plane = plane_weight.topk(k, dim=1)
            top_point = torch.gather(plane_point_index, 1, top_plane)
            top_normal = torch.gather(normal, 1, top_plane[..., None].expand(-1, -1, 3))
            selected_point = candidate[batch_index[:, None], top_point]
            arm = (selected_point - (previous_com + proposal_velocity)[:, None]) / radius[:, None, None]
            torque = torch.linalg.cross(arm, top_normal, dim=-1)
            pooling = top_weight / top_weight.sum(1, keepdim=True).clamp_min(1e-8)
            pooled_normal = (pooling[..., None] * top_normal).sum(1)
            pooled_arm = (pooling[..., None] * arm).sum(1)
            pooled_torque = (pooling[..., None] * torque).sum(1)
            strength = top_weight[:, 0]
            minimum = normalized.amin((1, 2))

            pooled_physical = (physical_hidden[:, frame] * point_mask[..., None]).sum(1)
            pooled_physical = pooled_physical / point_mask.sum(1, keepdim=True).clamp_min(1)
            rotation_6d = proposal_rotation[:, frame, :2].reshape(batch, 6)
            feature = torch.cat((
                pooled_physical, strength[:, None], minimum[:, None].clamp(-1, 2),
                pooled_normal, pooled_arm, pooled_torque,
                proposal_velocity / radius[:, None], previous_velocity / radius[:, None],
                rotation_6d, proposal_omega,
                proposal_com.new_full((batch, 1), frame / max(frames - 1, 1)),
            ), -1)
            hidden = self.recurrent(self.input(feature), hidden)
            linear_gate = strength[:, None] * torch.sigmoid(self.linear_activation(hidden))
            angular_gate = strength[:, None] * torch.sigmoid(self.angular_activation(hidden))
            velocity_delta = 0.25 * radius[:, None] * torch.tanh(self.velocity_delta(hidden))
            velocity_delta = linear_gate * velocity_delta
            angle_delta = angular_gate * self.max_angle * torch.tanh(self.axis_angle(hidden))
            rotation = proposal_rotation[:, frame] @ axis_angle_rotation(angle_delta)
            raw_com = previous_com + proposal_velocity + velocity_delta
            com, position, projected_minimum = GaussianContactRigidCorrector._project(
                raw_com, rotation, reference_shape, point_mask,
                boundary_point, normal, boundary_mask,
            )
            coms.append(com); rotations.append(rotation); positions.append(position)
            strengths.append(strength); minima.append(projected_minimum / radius)
            velocity_deltas.append(velocity_delta); angle_deltas.append(angle_delta)
            previous_velocity = com - previous_com
            previous_com = com
            previous_proposal_com = proposal_com[:, frame]
            previous_proposal_rotation = proposal_rotation[:, frame]

        return UnifiedContactOutput(
            torch.stack(coms, 1), torch.stack(rotations, 1), torch.stack(positions, 1),
            torch.stack(strengths, 1), torch.stack(minima, 1),
            torch.stack(velocity_deltas, 1), torch.stack(angle_deltas, 1),
        )


class UnifiedSE3ContactCorrectorV2(UnifiedSE3ContactCorrector):
    """V2 with independent recurrent dynamics for translation and rotation."""

    contract_version = "unified_se3_contact_corrector_v2"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden_dim = self.recurrent.hidden_size
        del self.recurrent
        self.linear_recurrent = nn.GRUCell(hidden_dim, hidden_dim)
        self.angular_recurrent = nn.GRUCell(hidden_dim, hidden_dim)

    def optimizer_parameter_groups(self, base_learning_rate: float):
        angular = [
            parameter for module in (
                self.angular_recurrent, self.axis_angle, self.angular_activation,
            ) for parameter in module.parameters() if parameter.requires_grad
        ]
        angular_ids = {id(parameter) for parameter in angular}
        shared_and_linear = [
            parameter for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in angular_ids
        ]
        groups = []
        if shared_and_linear:
            groups.append({"params": shared_and_linear, "lr": base_learning_rate})
        if angular:
            groups.append({"params": angular, "lr": 2.0 * base_learning_rate})
        return groups

    def forward(self, *args, **kwargs) -> UnifiedContactOutput:
        return _unified_v2_forward(self, *args, **kwargs)


class UnifiedSE3ContactCorrectorV3(UnifiedSE3ContactCorrectorV2):
    """Frozen contract for staged linear, angular, then joint optimization."""

    contract_version = "unified_se3_contact_corrector_v3_staged"


@dataclass
class UnifiedContactLoss:
    total: Tensor
    points: Tensor
    rotation: Tensor
    late_rotation: Tensor
    angular_velocity: Tensor
    spin_preservation: Tensor
    com_velocity: Tensor
    rest_com_velocity: Tensor
    tangential_rest_com_velocity: Tensor
    floor_tangential_rest_com_velocity: Tensor
    terminal_drift: Tensor
    support_gap: Tensor
    tail_floating: Tensor
    penetration: Tensor
    pre_contact_change: Tensor
    correction_size: Tensor

    def metrics(self) -> dict[str, Tensor]:
        return {name: value for name, value in self.__dict__.items() if name != "total"}


def _rotation_velocity(rotation: Tensor) -> Tensor:
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    value = rotation_matrix_to_vector(relative)
    return torch.cat((torch.zeros_like(value[:, :1]), value), 1)


def unified_contact_loss(
    output: UnifiedContactOutput, target_position: Tensor, target_mask: Tensor,
    target_rotation: Tensor, valid_rotation: Tensor, proposal_com: Tensor,
    proposal_rotation: Tensor, radius: Tensor, observed_com: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
    contact_fraction: float = 0.02, support_deadzone: float = 0.01,
    severe_float_fraction: float = 0.03, rest_speed_fraction: float = 0.01,
    tangential_rest_weight: float = 0.0,
    floor_tangential_rest_weight: float = 0.0,
) -> UnifiedContactLoss:
    frame_valid = target_mask.any(2)
    target_distance = point_plane_distance(target_position, boundary_point, boundary_normal)
    boundary_valid = target_mask[..., None] & boundary_mask[:, None, None, :]
    target_minimum = target_distance.masked_fill(~boundary_valid, torch.inf).amin((2, 3))
    contact = target_minimum <= contact_fraction * radius[:, None]
    occurred = contact.long().cumsum(1).gt(0)
    post = occurred & frame_valid

    normalized_point_delta = (output.position - target_position) / radius[:, None, None, None]
    point_error = F.smooth_l1_loss(
        normalized_point_delta, torch.zeros_like(normalized_point_delta),
        reduction="none", beta=0.02,
    ).sum(-1)
    points = (point_error * target_mask * occurred[..., None]).sum()
    points = points / (target_mask * occurred[..., None]).sum().clamp_min(1)

    rotation_valid = valid_rotation & frame_valid
    post_rotation_mask = occurred & rotation_valid
    rotation_error = rotation_chordal(output.rotation, target_rotation)
    rotation = (rotation_error * post_rotation_mask).sum() / post_rotation_mask.sum().clamp_min(1)
    late_start = max(output.com.shape[1] - 12, 0)
    late_mask = post_rotation_mask & (
        torch.arange(output.com.shape[1], device=output.com.device)[None] >= late_start
    )
    late_rotation = (rotation_error * late_mask).sum() / late_mask.sum().clamp_min(1)

    predicted_omega = _rotation_velocity(output.rotation)
    target_omega = _rotation_velocity(target_rotation)
    angular_pair_valid = torch.cat((
        torch.zeros_like(rotation_valid[:, :1]),
        rotation_valid[:, 1:] & rotation_valid[:, :-1],
    ), 1) & occurred
    omega_error = F.smooth_l1_loss(
        predicted_omega, target_omega, reduction="none", beta=0.01,
    ).sum(-1)
    angular_velocity = (omega_error * angular_pair_valid).sum() / angular_pair_valid.sum().clamp_min(1)
    target_omega_speed = torch.linalg.vector_norm(target_omega, dim=-1)
    predicted_omega_speed = torch.linalg.vector_norm(predicted_omega, dim=-1)
    spinning = angular_pair_valid & (target_omega_speed > 0.01)
    spin_error = torch.relu(target_omega_speed - predicted_omega_speed - 0.005).square()
    spin_preservation = (spin_error * spinning).sum() / spinning.sum().clamp_min(1)

    target_com = (target_position * target_mask[..., None]).sum(2)
    target_com = target_com / target_mask.sum(2, keepdim=True).clamp_min(1)
    target_previous = torch.cat((observed_com[:, None], target_com[:, :-1]), 1)
    output_previous = torch.cat((observed_com[:, None], output.com[:, :-1]), 1)
    target_velocity = (target_com - target_previous) / radius[:, None, None]
    output_velocity = (output.com - output_previous) / radius[:, None, None]
    com_velocity_error = F.smooth_l1_loss(
        output_velocity, target_velocity, reduction="none", beta=0.01,
    ).sum(-1)
    com_velocity = (com_velocity_error * post).sum() / post.sum().clamp_min(1)
    target_speed = torch.linalg.vector_norm(target_velocity, dim=-1)
    rest_candidate = occurred & frame_valid & (target_speed <= rest_speed_fraction)
    rest = rest_candidate.clone()
    if rest.shape[1] >= 3:
        rest[:, :2] = False
        rest[:, 2:] &= rest_candidate[:, 1:-1] & rest_candidate[:, :-2]
    rest_error = F.smooth_l1_loss(
        output_velocity, torch.zeros_like(output_velocity),
        reduction="none", beta=0.005,
    ).sum(-1)
    rest_com_velocity = (rest_error * rest).sum() / rest.sum().clamp_min(1)
    target_plane_minimum = target_distance.masked_fill(~boundary_valid, torch.inf).amin(2)
    closest_plane = target_plane_minimum.argmin(-1)
    normals = F.normalize(boundary_normal, dim=-1, eps=1e-8)
    selected_normal = torch.gather(
        normals[:, None].expand(-1, target_position.shape[1], -1, -1), 2,
        closest_plane[..., None, None].expand(-1, -1, 1, 3),
    ).squeeze(2)
    normal_speed = (output_velocity * selected_normal).sum(-1, keepdim=True)
    tangential_velocity = output_velocity - normal_speed * selected_normal
    tangential_error = F.smooth_l1_loss(
        tangential_velocity, torch.zeros_like(tangential_velocity),
        reduction="none", beta=0.005,
    ).sum(-1)
    tangential_rest_com_velocity = (
        (tangential_error * rest).sum() / rest.sum().clamp_min(1)
    )
    floor_rest = rest & (selected_normal[..., 2].abs() >= 0.9)
    floor_tangential_rest_com_velocity = (
        (tangential_error * floor_rest).sum() / floor_rest.sum().clamp_min(1)
    )
    output_late_delta = (output.com - output.com[:, late_start:late_start + 1]) / radius[:, None, None]
    target_late_delta = (target_com - target_com[:, late_start:late_start + 1]) / radius[:, None, None]
    drift = F.smooth_l1_loss(
        output_late_delta, target_late_delta, reduction="none", beta=0.005,
    ).sum(-1)
    terminal_mask = rest & (
        torch.arange(rest.shape[1], device=rest.device)[None] >= late_start
    )
    terminal_drift = (drift * terminal_mask).sum() / terminal_mask.sum().clamp_min(1)

    support_error = torch.relu(output.minimum_distance - support_deadzone).square()
    support_gap = (support_error * contact).sum() / contact.sum().clamp_min(1)
    severe = torch.relu(output.minimum_distance - severe_float_fraction).square()
    severe = severe.masked_fill(~contact, 0.0)
    top_count = min(4, severe.shape[1])
    tail_floating = severe.topk(top_count, dim=1).values.mean()
    penetration = torch.relu(-output.minimum_distance).square()
    penetration = (penetration * frame_valid).sum() / frame_valid.sum().clamp_min(1)

    com_change = ((output.com - proposal_com) / radius[:, None, None]).square().sum(-1)
    rotation_change = rotation_chordal(output.rotation, proposal_rotation)
    pre = (~occurred) & frame_valid
    pre_contact_change = ((com_change + rotation_change) * pre).sum() / pre.sum().clamp_min(1)
    correction_size = (
        (output.velocity_correction / radius[:, None, None]).square().sum(-1)
        + output.angular_correction.square().sum(-1)
    ).mean()

    total = (
        points + rotation + 0.5 * late_rotation
        + angular_velocity + 0.5 * spin_preservation
        + com_velocity + 7.5 * rest_com_velocity
        + tangential_rest_weight * tangential_rest_com_velocity
        + floor_tangential_rest_weight * floor_tangential_rest_com_velocity
        + 3.0 * terminal_drift
        + 15.0 * support_gap + 5.0 * tail_floating
        + 10.0 * penetration + 0.5 * pre_contact_change
        + 0.05 * correction_size
    )
    return UnifiedContactLoss(
        total, points, rotation, late_rotation, angular_velocity,
        spin_preservation, com_velocity, rest_com_velocity,
        tangential_rest_com_velocity, floor_tangential_rest_com_velocity,
        terminal_drift,
        support_gap, tail_floating, penetration, pre_contact_change,
        correction_size,
    )


def _unified_v2_forward(
    model: UnifiedSE3ContactCorrectorV2,
    proposal_com: Tensor, proposal_rotation: Tensor,
    reference_shape: Tensor, physical_hidden: Tensor, point_mask: Tensor,
    radius: Tensor, observed_com: Tensor, boundary_point: Tensor,
    boundary_normal: Tensor, boundary_mask: Tensor | None = None,
    boundary_velocity: Tensor | None = None,
) -> UnifiedContactOutput:
    """V2 forward kept explicit so its architecture contract stays frozen."""
    del boundary_velocity
    if boundary_mask is None:
        boundary_mask = torch.ones(
            boundary_point.shape[:2], dtype=torch.bool, device=boundary_point.device,
        )
    batch, frames = proposal_com.shape[:2]
    normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
    linear_hidden = proposal_com.new_zeros(batch, model.linear_recurrent.hidden_size)
    angular_hidden = proposal_com.new_zeros(batch, model.angular_recurrent.hidden_size)
    previous_com = observed_com
    previous_velocity = proposal_com[:, 0] - observed_com
    previous_proposal_com = observed_com
    previous_proposal_rotation = proposal_rotation[:, 0]
    batch_index = torch.arange(batch, device=proposal_com.device)
    coms, rotations, positions, strengths, minima = [], [], [], [], []
    velocity_deltas, angle_deltas = [], []
    for frame in range(frames):
        proposal_velocity = proposal_com[:, frame] - previous_proposal_com
        relative_rotation = previous_proposal_rotation.transpose(-1, -2) @ proposal_rotation[:, frame]
        proposal_omega = rotation_matrix_to_vector(relative_rotation)
        rotated_proposal = torch.einsum("bni,bij->bnj", reference_shape, proposal_rotation[:, frame])
        candidate = previous_com[:, None] + proposal_velocity[:, None] + rotated_proposal
        distance = point_plane_distance(candidate, boundary_point, normal)
        valid = point_mask[:, :, None] & boundary_mask[:, None, :]
        normalized = distance.masked_fill(~valid, torch.inf) / radius[:, None, None]
        gaussian = torch.exp(-0.5 * (normalized.clamp_min(0) / model.sigma).square())
        gaussian = torch.where(normalized < 0, torch.ones_like(gaussian), gaussian)
        incoming = torch.einsum("bi,bmi->bm", proposal_velocity, normal)
        approach = torch.sigmoid(-incoming / (0.02 * radius[:, None]).clamp_min(1e-6))
        point_weight = gaussian.masked_fill(~valid, 0.0) * approach[:, None, :]
        plane_weight, plane_point_index = point_weight.max(1)
        plane_weight = plane_weight.masked_fill(~boundary_mask, 0.0)
        k = min(model.boundary_top_k, plane_weight.shape[1])
        top_weight, top_plane = plane_weight.topk(k, dim=1)
        top_point = torch.gather(plane_point_index, 1, top_plane)
        top_normal = torch.gather(normal, 1, top_plane[..., None].expand(-1, -1, 3))
        selected_point = candidate[batch_index[:, None], top_point]
        arm = (selected_point - (previous_com + proposal_velocity)[:, None]) / radius[:, None, None]
        torque = torch.linalg.cross(arm, top_normal, dim=-1)
        pooling = top_weight / top_weight.sum(1, keepdim=True).clamp_min(1e-8)
        pooled_normal = (pooling[..., None] * top_normal).sum(1)
        pooled_arm = (pooling[..., None] * arm).sum(1)
        pooled_torque = (pooling[..., None] * torque).sum(1)
        strength = top_weight[:, 0]
        minimum = normalized.amin((1, 2))
        pooled_physical = (physical_hidden[:, frame] * point_mask[..., None]).sum(1)
        pooled_physical /= point_mask.sum(1, keepdim=True).clamp_min(1)
        feature = torch.cat((
            pooled_physical, strength[:, None], minimum[:, None].clamp(-1, 2),
            pooled_normal, pooled_arm, pooled_torque,
            proposal_velocity / radius[:, None], previous_velocity / radius[:, None],
            proposal_rotation[:, frame, :2].reshape(batch, 6), proposal_omega,
            proposal_com.new_full((batch, 1), frame / max(frames - 1, 1)),
        ), -1)
        encoded = model.input(feature)
        linear_hidden = model.linear_recurrent(encoded, linear_hidden)
        angular_hidden = model.angular_recurrent(encoded, angular_hidden)
        linear_gate = strength[:, None] * torch.sigmoid(model.linear_activation(linear_hidden))
        angular_gate = strength[:, None] * torch.sigmoid(model.angular_activation(angular_hidden))
        velocity_delta = linear_gate * 0.25 * radius[:, None] * torch.tanh(model.velocity_delta(linear_hidden))
        angle_delta = angular_gate * model.max_angle * torch.tanh(model.axis_angle(angular_hidden))
        rotation = proposal_rotation[:, frame] @ axis_angle_rotation(angle_delta)
        raw_com = previous_com + proposal_velocity + velocity_delta
        com, position, projected_minimum = GaussianContactRigidCorrector._project(
            raw_com, rotation, reference_shape, point_mask,
            boundary_point, normal, boundary_mask,
        )
        coms.append(com); rotations.append(rotation); positions.append(position)
        strengths.append(strength); minima.append(projected_minimum / radius)
        velocity_deltas.append(velocity_delta); angle_deltas.append(angle_delta)
        previous_velocity = com - previous_com
        previous_com = com
        previous_proposal_com = proposal_com[:, frame]
        previous_proposal_rotation = proposal_rotation[:, frame]
    return UnifiedContactOutput(
        torch.stack(coms, 1), torch.stack(rotations, 1), torch.stack(positions, 1),
        torch.stack(strengths, 1), torch.stack(minima, 1),
        torch.stack(velocity_deltas, 1), torch.stack(angle_deltas, 1),
    )
