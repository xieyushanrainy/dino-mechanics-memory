from __future__ import annotations

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import (
    ResidualBlock,
    encode_increments,
    so3_exp,
    timestep_embedding,
)


CHANNELS = 54
INITIAL_LINEAR = slice(0, 3)
INITIAL_ANGULAR = slice(3, 6)
CONTACT = slice(6, 12)
LINEAR_IMPULSE = slice(12, 30)
ANGULAR_IMPULSE = slice(30, 48)
RESIDUAL_LINEAR = slice(48, 51)
RESIDUAL_ANGULAR = slice(51, 54)


def plane_geometry(data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    position = data["com"][:, :, None] + torch.einsum(
        "bni,btij->btnj", data["physics_reference"], data["rotation"]
    )
    normal = torch.nn.functional.normalize(data["physics_boundary_normal"], dim=-1)
    relative = position[..., None, :] - data["physics_boundary_point"][:, None, None]
    gap = torch.einsum("btnmi,bmi->btnm", relative, normal).amin(2)
    gap = gap / data["radius"][:, None, None].clamp_min(1e-6)
    active = (
        (gap <= 0.02) & data["physics_boundary_mask"][:, None]
        & data["valid"][:, :, None]
    )
    return gap, active


def estimate_gravity(data: dict[str, torch.Tensor], active: torch.Tensor) -> torch.Tensor:
    previous = torch.cat((data["observed_com"][:, None], data["com"][:, :-1]), 1)
    velocity = (data["com"] - previous) / data["radius"][:, None, None].clamp_min(1e-6)
    acceleration = velocity[:, 1:] - velocity[:, :-1]
    free = (~active[:, 1:].any(-1)) & data["valid"][:, 1:]
    return acceleration[free].median(0).values


def make_wrench_targets(data: dict[str, torch.Tensor], gravity: torch.Tensor | None = None,
                        coupled_torque: bool = False):
    _, active = plane_geometry(data)
    if gravity is None:
        gravity = estimate_gravity(data, active)
    previous = torch.cat((data["observed_com"][:, None], data["com"][:, :-1]), 1)
    velocity = (data["com"] - previous) / data["radius"][:, None, None].clamp_min(1e-6)
    omega = encode_increments(
        data["observed_rotation"], data["rotation"], data["observed_com"],
        data["com"], data["radius"], False,
    )
    net_linear = torch.zeros_like(velocity)
    net_angular = torch.zeros_like(omega)
    net_linear[:, 1:] = velocity[:, 1:] - velocity[:, :-1] - gravity[None, None]
    net_angular[:, 1:] = omega[:, 1:] - omega[:, :-1]
    count = active.sum(-1, keepdim=True).clamp_min(1)
    normal = torch.nn.functional.normalize(data["physics_boundary_normal"], dim=-1)
    linear = active[..., None] * (net_linear[:, :, None] / count[..., None])
    normal_component = (linear * normal[:, None]).sum(-1, keepdim=True)
    linear = linear + torch.relu(-normal_component) * normal[:, None] * active[..., None]
    angular = active[..., None] * (net_angular[:, :, None] / count[..., None])
    if coupled_torque:
        previous_rotation = torch.cat((
            data["observed_rotation"][:, None], data["rotation"][:, :-1]
        ), 1)
        lever = closest_lever_arm(
            previous, previous_rotation, data["physics_reference"],
            data["physics_boundary_point"], data["physics_boundary_normal"],
        ) / data["radius"][:, None, None, None].clamp_min(1e-6)
        # Store only the correction to lever-arm torque.  The decoder always
        # injects r x J itself, making contact force a cause of angular motion.
        angular = angular - torch.linalg.cross(lever, linear)
    residual_linear = net_linear - linear.sum(-2)
    if coupled_torque:
        residual_angular = net_angular - (
            torch.linalg.cross(lever, linear) + angular
        ).sum(-2)
    else:
        residual_angular = net_angular - angular.sum(-2)
    frames = data["com"].shape[1]
    initial_linear = velocity[:, :1].expand(-1, frames, -1)
    initial_angular = omega[:, :1].expand(-1, frames, -1)
    token = torch.cat((
        initial_linear, initial_angular,
        active.to(torch.float32) * 2 - 1,
        linear.flatten(-2), angular.flatten(-2),
        residual_linear, residual_angular,
    ), -1)
    data["oracle_contact"] = active
    data["target_velocity"] = velocity
    data["target_omega"] = omega
    data["net_linear_impulse"] = net_linear
    data["net_angular_impulse"] = net_angular
    data["token"] = token
    return data, gravity


def decode_wrench_recurrence(
    token: torch.Tensor,
    observed_com: torch.Tensor,
    observed_rotation: torch.Tensor,
    radius: torch.Tensor,
    boundary_normal: torch.Tensor,
    active: torch.Tensor,
    gravity: torch.Tensor,
    enforce_nonnegative_normal: bool = True,
    reference: torch.Tensor | None = None,
    boundary_point: torch.Tensor | None = None,
    coupled_torque: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode contact wrenches; no independently generated pose path exists."""
    initial_velocity = token[..., INITIAL_LINEAR].mean(-2)
    initial_omega = token[..., INITIAL_ANGULAR].mean(-2)
    linear = token[..., LINEAR_IMPULSE].reshape(*token.shape[:-1], 6, 3)
    angular = token[..., ANGULAR_IMPULSE].reshape(*token.shape[:-1], 6, 3)
    residual_linear = token[..., RESIDUAL_LINEAR]
    residual_angular = token[..., RESIDUAL_ANGULAR]
    active_float = active.to(token.dtype)
    normal = torch.nn.functional.normalize(boundary_normal, dim=-1)
    # Tangential impulse is allowed, but attractive normal impulse is not.
    if enforce_nonnegative_normal:
        normal_component = (linear * normal[:, None]).sum(-1, keepdim=True)
        linear = linear + torch.relu(-normal_component) * normal[:, None]
    linear = linear * active_float[..., None]
    angular = angular * active_float[..., None]
    coms, rotations, velocities, omegas = [], [], [], []
    com, rotation = observed_com, observed_rotation
    velocity, omega = initial_velocity, initial_omega
    for frame in range(token.shape[-2]):
        if frame:
            velocity = (
                velocity + gravity[None] + residual_linear[:, frame]
                + linear[:, frame].sum(-2)
            )
            angular_change = angular[:, frame]
            if coupled_torque:
                if reference is None or boundary_point is None:
                    raise ValueError("coupled torque requires reference points and boundary points")
                lever = closest_lever_arm(
                    com[:, None], rotation[:, None], reference,
                    boundary_point, boundary_normal,
                )[:, 0] / radius[:, None, None].clamp_min(1e-6)
                angular_change = angular_change + torch.linalg.cross(
                    lever, linear[:, frame]
                )
            omega = omega + residual_angular[:, frame] + angular_change.sum(-2)
        com = com + velocity * radius[:, None]
        rotation = rotation @ so3_exp(omega)
        coms.append(com)
        rotations.append(rotation)
        velocities.append(velocity)
        omegas.append(omega)
    return (
        torch.stack(coms, 1), torch.stack(rotations, 1),
        torch.stack(velocities, 1), torch.stack(omegas, 1),
    )


def closest_lever_arm(com, rotation, reference, boundary_point, boundary_normal):
    """World-frame COM-to-contact lever arm for every frame and plane."""
    rotated = torch.einsum("bni,btij->btnj", reference, rotation)
    position = com[:, :, None] + rotated
    normal = torch.nn.functional.normalize(boundary_normal, dim=-1)
    relative = position[..., None, :] - boundary_point[:, None, None]
    distance = torch.einsum("btnmi,bmi->btnm", relative, normal)
    index = distance.argmin(2)
    expanded = index[:, :, None, :, None].expand(-1, -1, 1, -1, 3)
    lever = rotated[:, :, :, None].expand(-1, -1, -1, boundary_point.shape[1], -1)
    return torch.gather(lever, 2, expanded).squeeze(2)


class WrenchDenoiser(nn.Module):
    """Diffuses contact wrenches and recomputes their recurrent pose each step."""

    channels = CHANNELS

    def __init__(self, condition_dim, frames, abar, token_mean, token_scale,
                 width=192, blocks=6, refinement_blocks=2,
                 contact_mode="oracle", coupled_torque=False):
        super().__init__()
        self.frames = frames
        self.width = width
        self.contact_mode = contact_mode
        self.coupled_torque = coupled_torque
        self.register_buffer("abar", abar.detach().clone())
        self.register_buffer("token_mean", token_mean.detach().clone())
        self.register_buffer("token_scale", token_scale.detach().clone())
        self.input = nn.Conv1d(CHANNELS, width, 3, padding=1)
        self.frame = nn.Parameter(torch.randn(1, width, frames) * 0.02)
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.seed_output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, CHANNELS, 3, padding=1)
        )
        self.plane = nn.Sequential(nn.Linear(14, width), nn.SiLU(), nn.Linear(width, width))
        self.cross_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.geometry_gate = nn.Parameter(torch.zeros(()))
        self.refinement = nn.ModuleList(
            ResidualBlock(width, width) for _ in range(refinement_blocks)
        )
        self.delta_output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, CHANNELS, 3, padding=1)
        )
        nn.init.zeros_(self.delta_output[-1].weight)
        nn.init.zeros_(self.delta_output[-1].bias)

    def initialize_temporal(self, state: dict[str, torch.Tensor]):
        """Reuse temporal dynamics without copying the incompatible pose I/O."""
        with torch.no_grad():
            self.frame.copy_(state["frame"])
            self.condition.load_state_dict({
                key.removeprefix("condition."): value
                for key, value in state.items() if key.startswith("condition.")
            })
            for index, block in enumerate(self.blocks):
                prefix = f"blocks.{index}."
                block.load_state_dict({
                    key.removeprefix(prefix): value
                    for key, value in state.items() if key.startswith(prefix)
                })

    def _clean(self, noisy, step, epsilon):
        a = self.abar[step][:, None, None]
        return ((noisy - torch.sqrt(1 - a) * epsilon) / torch.sqrt(a)).clamp(-6, 6)

    def _geometry_message(self, clean, hidden, geometry, oracle_contact):
        physical = clean * self.token_scale + self.token_mean
        predicted_contact = torch.sigmoid(3.0 * physical[..., CONTACT])
        # Keep the learned activation soft during denoising so contact probability
        # receives gradients through the mechanics recurrence.  It is thresholded
        # only for contact classification metrics.
        active = oracle_contact if self.contact_mode == "oracle" else predicted_contact
        com, rotation, _, _ = decode_wrench_recurrence(
            physical, geometry["observed_com"], geometry["observed_rotation"],
            geometry["radius"], geometry["boundary_normal"], active,
            geometry["gravity"], True, geometry["reference"],
            geometry["boundary_point"], self.coupled_torque,
        )
        position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", geometry["reference"], rotation
        )
        normal = torch.nn.functional.normalize(geometry["boundary_normal"], dim=-1)
        relative = position[..., None, :] - geometry["boundary_point"][:, None, None]
        gap = torch.einsum("btnmi,bmi->btnm", relative, normal).amin(2)
        gap = gap / geometry["radius"][:, None, None].clamp_min(1e-6)
        previous = torch.cat((geometry["observed_com"][:, None], com[:, :-1]), 1)
        velocity = (com - previous) / geometry["radius"][:, None, None].clamp_min(1e-6)
        normal_velocity = torch.einsum("bti,bmi->btm", velocity, normal)
        tangent = velocity[:, :, None] - normal_velocity[..., None] * normal[:, None]
        relative_point = (
            geometry["boundary_point"][:, None] - com[:, :, None]
        ) / geometry["radius"][:, None, None, None].clamp_min(1e-6)
        linear = physical[..., LINEAR_IMPULSE].reshape(*physical.shape[:-1], 6, 3)
        magnitude = torch.linalg.vector_norm(linear, dim=-1)
        contact_value = active.to(physical.dtype)
        mask_value = geometry["boundary_mask"][:, None].expand_as(gap).to(gap.dtype)
        token = torch.cat((
            normal[:, None].expand(-1, com.shape[1], -1, -1), relative_point,
            gap[..., None], normal_velocity[..., None], tangent,
            contact_value[..., None], magnitude[..., None], mask_value[..., None],
        ), -1)
        batch, frames, planes, _ = token.shape
        key = self.plane(token.reshape(batch * frames, planes, -1))
        query = hidden.transpose(1, 2).reshape(batch * frames, 1, -1)
        mask = (~geometry["boundary_mask"][:, None].expand(-1, frames, -1)).reshape(
            batch * frames, planes
        )
        attended, _ = self.cross_attention(
            query, key, key, key_padding_mask=mask, need_weights=False
        )
        return attended.reshape(batch, frames, -1).transpose(1, 2)

    def forward(self, noisy, step, condition, geometry, oracle_contact):
        time = timestep_embedding(step, self.width).to(noisy.dtype)
        context = self.condition(torch.cat((condition, time), -1))
        hidden = self.input(noisy.transpose(1, 2)) + self.frame
        for block in self.blocks:
            hidden = block(hidden, context)
        seed = self.seed_output(hidden).transpose(1, 2)
        clean = self._clean(noisy, step, seed)
        message = self._geometry_message(clean, hidden, geometry, oracle_contact)
        refined = hidden + torch.tanh(self.geometry_gate) * message
        for block in self.refinement:
            refined = block(refined, context)
        return seed + self.delta_output(refined).transpose(1, 2)


@torch.no_grad()
def sample_wrench_ddim(model, condition, geometry, oracle_contact, shape,
                       steps, generator):
    x = torch.randn(shape, device=condition.device, generator=generator)
    for index in range(steps - 1, -1, -1):
        step = torch.full((shape[0],), index, device=condition.device, dtype=torch.long)
        epsilon = model(x, step, condition, geometry, oracle_contact)
        a = model.abar[index]
        clean = ((x - torch.sqrt(1 - a) * epsilon) / torch.sqrt(a)).clamp(-6, 6)
        if index:
            x = (
                torch.sqrt(model.abar[index - 1]) * clean
                + torch.sqrt(1 - model.abar[index - 1]) * epsilon
            )
        else:
            x = clean
    return x
