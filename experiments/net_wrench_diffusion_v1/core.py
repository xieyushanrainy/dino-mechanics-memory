from __future__ import annotations

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import (
    ResidualBlock,
    encode_increments,
    so3_exp,
    timestep_embedding,
)
from experiments.impulse_recurrence_diffusion_v1.core import plane_geometry


CHANNELS = 18
INITIAL_LINEAR = slice(0, 3)
INITIAL_ANGULAR = slice(3, 6)
CONTACT = slice(6, 12)
NET_LINEAR = slice(12, 15)
NET_ANGULAR = slice(15, 18)


def make_net_targets(data: dict[str, torch.Tensor], gravity=None):
    _, active = plane_geometry(data)
    previous = torch.cat((data["observed_com"][:, None], data["com"][:, :-1]), 1)
    velocity = (data["com"] - previous) / data["radius"][:, None, None].clamp_min(1e-6)
    omega = encode_increments(
        data["observed_rotation"], data["rotation"], data["observed_com"],
        data["com"], data["radius"], False,
    )
    if gravity is None:
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        free = (~active[:, 1:].any(-1)) & data["valid"][:, 1:]
        gravity = acceleration[free].median(0).values
    net_linear = torch.zeros_like(velocity)
    net_angular = torch.zeros_like(omega)
    net_linear[:, 1:] = velocity[:, 1:] - velocity[:, :-1] - gravity[None, None]
    net_angular[:, 1:] = omega[:, 1:] - omega[:, :-1]
    frames = data["com"].shape[1]
    token = torch.cat((
        velocity[:, :1].expand(-1, frames, -1),
        omega[:, :1].expand(-1, frames, -1),
        active.to(torch.float32) * 2 - 1,
        net_linear, net_angular,
    ), -1)
    data["oracle_contact"] = active
    data["target_velocity"] = velocity
    data["target_omega"] = omega
    data["token"] = token
    return data, gravity


def decode_net_wrench(token, observed_com, observed_rotation, radius, gravity):
    initial_velocity = token[..., INITIAL_LINEAR].mean(-2)
    initial_omega = token[..., INITIAL_ANGULAR].mean(-2)
    force = token[..., NET_LINEAR]
    torque = token[..., NET_ANGULAR]
    com, rotation = observed_com, observed_rotation
    velocity, omega = initial_velocity, initial_omega
    coms, rotations, velocities, omegas = [], [], [], []
    for frame in range(token.shape[-2]):
        if frame:
            velocity = velocity + gravity[None] + force[:, frame]
            omega = omega + torque[:, frame]
        com = com + velocity * radius[:, None]
        rotation = rotation @ so3_exp(omega)
        coms.append(com)
        rotations.append(rotation)
        velocities.append(velocity)
        omegas.append(omega)
    return tuple(torch.stack(value, 1) for value in (coms, rotations, velocities, omegas))


class NetWrenchDenoiser(nn.Module):
    channels = CHANNELS

    def __init__(self, condition_dim, frames, abar, token_mean, token_scale,
                 width=192, blocks=6, refinement_blocks=2,
                 contact_mode="oracle", prediction_type="epsilon"):
        super().__init__()
        self.frames = frames
        self.width = width
        self.contact_mode = contact_mode
        self.prediction_type = prediction_type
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

    def initialize_temporal(self, state):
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

    def clean_from_prediction(self, noisy, step, prediction):
        if self.prediction_type == "x0":
            return prediction.clamp(-6, 6)
        a = self.abar[step][:, None, None]
        return ((noisy - torch.sqrt(1 - a) * prediction) / torch.sqrt(a)).clamp(-6, 6)

    def _geometry_message(self, clean, hidden, geometry, oracle_contact):
        physical = clean * self.token_scale + self.token_mean
        probability = torch.sigmoid(3.0 * physical[..., CONTACT])
        active = oracle_contact if self.contact_mode == "oracle" else probability
        com, rotation, _, _ = decode_net_wrench(
            physical, geometry["observed_com"], geometry["observed_rotation"],
            geometry["radius"], geometry["gravity"],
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
        support = torch.einsum("bti,bmi->btm", physical[..., NET_LINEAR], normal)
        mask_value = geometry["boundary_mask"][:, None].expand_as(gap).to(gap.dtype)
        plane_token = torch.cat((
            normal[:, None].expand(-1, com.shape[1], -1, -1), relative_point,
            gap[..., None], normal_velocity[..., None], tangent,
            active.to(gap.dtype)[..., None], support[..., None], mask_value[..., None],
        ), -1)
        batch, frames, planes, _ = plane_token.shape
        key = self.plane(plane_token.reshape(batch * frames, planes, -1))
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
        clean = self.clean_from_prediction(noisy, step, seed)
        message = self._geometry_message(clean, hidden, geometry, oracle_contact)
        refined = hidden + torch.tanh(self.geometry_gate) * message
        for block in self.refinement:
            refined = block(refined, context)
        return seed + self.delta_output(refined).transpose(1, 2)


@torch.no_grad()
def sample_ddim(model, condition, geometry, oracle_contact, shape, generator):
    x = torch.randn(shape, device=condition.device, generator=generator)
    for index in range(len(model.abar) - 1, -1, -1):
        step = torch.full((shape[0],), index, device=condition.device, dtype=torch.long)
        prediction = model(x, step, condition, geometry, oracle_contact)
        clean = model.clean_from_prediction(x, step, prediction)
        a = model.abar[index]
        epsilon = (x - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
        if index:
            x = torch.sqrt(model.abar[index - 1]) * clean + torch.sqrt(
                1 - model.abar[index - 1]
            ) * epsilon
        else:
            x = clean
    return x
