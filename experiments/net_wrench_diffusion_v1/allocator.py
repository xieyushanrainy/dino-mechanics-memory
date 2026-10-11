from __future__ import annotations

import torch
from torch import nn

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.core import so3_exp


class PlaneWrenchAllocator(nn.Module):
    """Learn plane-local impulses whose aggregate drives the rigid recurrence."""

    def __init__(self, width=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 7),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[0] = -4.0

    def step(self, com, rotation, velocity, omega, proposed_force, proposed_torque,
             radius, reference, boundary_point, boundary_normal, active):
        rotated = torch.einsum("bni,bij->bnj", reference, rotation)
        position = com[:, None] + rotated
        normal = torch.nn.functional.normalize(boundary_normal, dim=-1)
        relative = position[:, :, None] - boundary_point[:, None]
        distance = torch.einsum("bnmi,bmi->bnm", relative, normal)
        index = distance.argmin(1)
        expanded = index[:, None, :, None].expand(-1, 1, -1, 3)
        lever = torch.gather(
            rotated[:, :, None].expand(-1, -1, boundary_point.shape[1], -1),
            1, expanded,
        ).squeeze(1)
        lever = lever / radius[:, None, None].clamp_min(1e-6)
        gap = distance.amin(1) / radius[:, None].clamp_min(1e-6)
        features = torch.cat((
            normal, lever, gap[..., None],
            proposed_force[:, None].expand(-1, normal.shape[1], -1),
            proposed_torque[:, None].expand(-1, normal.shape[1], -1),
            velocity[:, None].expand(-1, normal.shape[1], -1),
            omega[:, None].expand(-1, normal.shape[1], -1),
            active[..., None].to(com.dtype),
        ), -1)
        output = self.net(features)
        magnitude = torch.nn.functional.softplus(output[..., :1])
        tangent = output[..., 1:4]
        tangent = tangent - (tangent * normal).sum(-1, keepdim=True) * normal
        impulse = (magnitude * normal + tangent) * active[..., None]
        correction = output[..., 4:7] * active[..., None]
        torque = torch.linalg.cross(lever, impulse) + correction
        allocated_force = impulse.sum(1)
        allocated_torque = torque.sum(1)
        contacted = active.any(-1, keepdim=True)
        force = torch.where(contacted, allocated_force, proposed_force)
        torque = torch.where(contacted, allocated_torque, proposed_torque)
        return force, torque, correction, gap

    def rollout(self, token, observed_com, observed_rotation, radius, gravity,
                reference, boundary_point, boundary_normal, active):
        initial_velocity = token[..., :3].mean(-2)
        initial_omega = token[..., 3:6].mean(-2)
        proposed_force = token[..., 12:15]
        proposed_torque = token[..., 15:18]
        com, rotation = observed_com, observed_rotation
        velocity, omega = initial_velocity, initial_omega
        fields = ([], [], [], [], [], [], [], [])
        for frame in range(token.shape[1]):
            if frame:
                force, torque, correction, gap = self.step(
                    com, rotation, velocity, omega, proposed_force[:, frame],
                    proposed_torque[:, frame], radius, reference, boundary_point,
                    boundary_normal, active[:, frame],
                )
                velocity = velocity + gravity[None] + force
                omega = omega + torque
            else:
                force, torque = proposed_force[:, frame], proposed_torque[:, frame]
                correction = torch.zeros(
                    token.shape[0], boundary_point.shape[1], 3,
                    device=token.device, dtype=token.dtype,
                )
                gap = torch.zeros(
                    token.shape[0], boundary_point.shape[1],
                    device=token.device, dtype=token.dtype,
                )
            com = com + velocity * radius[:, None]
            rotation = rotation @ so3_exp(omega)
            for target, value in zip(
                fields, (com, rotation, velocity, omega, force, torque, correction, gap)
            ):
                target.append(value)
        return tuple(torch.stack(value, 1) for value in fields)


def allocator_loss(allocator, batch, gravity):
    com, rotation, velocity, omega, force, torque, correction, gap = allocator.rollout(
        batch["token"], batch["observed_com"], batch["observed_rotation"],
        batch["radius"], gravity, batch["physics_reference"],
        batch["physics_boundary_point"], batch["physics_boundary_normal"],
        batch["oracle_contact"],
    )
    valid = batch["valid"].to(com.dtype)
    weight = torch.linspace(1, 3, com.shape[1], device=com.device)[None] * valid
    target_force = batch["token"][..., 12:15]
    target_torque = batch["token"][..., 15:18]
    wrench = (
        (force - target_force).square().sum(-1)
        + (torque - target_torque).square().sum(-1)
    )
    wrench = (wrench * valid).sum() / valid.sum().clamp_min(1)
    com_error = (com - batch["com"]) / batch["radius"][:, None, None].clamp_min(1e-6)
    com_loss = (com_error.square().sum(-1) * weight).sum() / weight.sum().clamp_min(1)
    rotation_loss = (rotation_geodesic(rotation, batch["rotation"]).square() * weight).sum()
    rotation_loss = rotation_loss / weight.sum().clamp_min(1)
    active = batch["oracle_contact"].to(com.dtype)
    contact_gap = (gap.square() * active).sum() / active.sum().clamp_min(1)
    correction_loss = (correction.square().sum(-1) * active).sum() / active.sum().clamp_min(1)
    loss = 20 * wrench + com_loss + rotation_loss + 0.1 * contact_gap + 0.01 * correction_loss
    return loss, {
        "wrench": wrench, "com": com_loss, "rotation": rotation_loss,
        "contact_gap": contact_gap, "torque_correction": correction_loss,
    }
