from __future__ import annotations

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import (
    ResidualBlock,
    decode_increments,
    timestep_embedding,
)


class ContactBoundaryGraph(nn.Module):
    """Dynamic point-to-plane graph with contact and impulse on every edge."""

    def __init__(self, physical_dim: int = 32, message_dim: int = 64,
                 top_k: int = 3, cutoff_fraction: float = 0.25,
                 temperature: float = 0.05, pooling: str = "mean"):
        super().__init__()
        if pooling not in {"mean", "contact"}:
            raise ValueError(f"unknown graph pooling {pooling}")
        self.pooling = pooling
        self.top_k = top_k
        self.cutoff_fraction = cutoff_fraction
        self.temperature = temperature
        # point hidden + normal(3) + gap + normal velocity + tangent(3)
        # + contact activation + normal impulse
        self.edge = nn.Sequential(
            nn.LayerNorm(physical_dim + 10),
            nn.Linear(physical_dim + 10, physical_dim), nn.SiLU(),
            nn.Linear(physical_dim, message_dim), nn.SiLU(),
        )

    def forward(self, point_hidden, position, radius, boundary_point,
                boundary_normal, boundary_mask, contact, impulse):
        normal = torch.nn.functional.normalize(boundary_normal, dim=-1, eps=1e-8)
        relative = position[..., None, :] - boundary_point[:, None, None]
        signed = torch.einsum("btnmi,bmi->btnm", relative, normal)
        previous = torch.cat((position[:, :1], position[:, :-1]), 1)
        velocity = (position - previous) / radius[:, None, None, None].clamp_min(1e-6)
        normal_velocity = torch.einsum(
            "btnmi,bmi->btnm", velocity[..., None, :], normal,
        )
        tangent = velocity[..., None, :] - normal_velocity[..., None] * normal[:, None, None]
        normalized_signed = signed / radius[:, None, None, None].clamp_min(1e-6)
        valid = boundary_mask[:, None, None].expand_as(normalized_signed)
        k = min(self.top_k, boundary_point.shape[1])
        distance = normalized_signed.abs().masked_fill(~valid, torch.inf)
        _, index = torch.topk(distance, k, dim=-1, largest=False)

        def gather_last(value):
            expanded = index[..., None].expand(*index.shape, value.shape[-1])
            return torch.gather(value, 3, expanded)

        selected_valid = torch.gather(valid, -1, index)
        selected_normal = gather_last(normal[:, None, None].expand_as(relative))
        selected_tangent = gather_last(tangent)
        selected_gap = torch.gather(normalized_signed, -1, index)
        selected_nv = torch.gather(normal_velocity, -1, index)
        contact_all = contact[:, :, None].expand(-1, -1, position.shape[2], -1)
        impulse_all = impulse[:, :, None].expand_as(contact_all)
        selected_contact = torch.gather(contact_all, -1, index)
        selected_impulse = torch.gather(impulse_all, -1, index)
        selected_hidden = point_hidden[..., None, :].expand(-1, -1, -1, k, -1)
        feature = torch.cat((
            selected_hidden, selected_normal, selected_gap[..., None],
            selected_nv[..., None], selected_tangent,
            selected_contact[..., None], selected_impulse[..., None],
        ), -1)
        weight = torch.sigmoid(
            (self.cutoff_fraction - selected_gap) / self.temperature
        ) * selected_valid
        message = self.edge(feature) * weight[..., None]
        point_message = message.sum(3) / selected_valid.sum(3, keepdim=True).clamp_min(1)
        if self.pooling == "contact":
            importance = weight.sum(-1)
            global_message = (point_message * importance[..., None]).sum(2)
            global_message = global_message / importance.sum(2, keepdim=True).clamp_min(1e-6)
        else:
            global_message = point_message.mean(2)
        return global_message, normalized_signed


class MechanicsDenoiser(nn.Module):
    """SE(3), contact and impulse denoiser with step-updated boundary geometry."""

    channels = 18

    def __init__(self, condition_dim: int, frames: int, abar: torch.Tensor,
                 token_mean: torch.Tensor, token_scale: torch.Tensor,
                 width: int = 192, blocks: int = 6, refinement_blocks: int = 2,
                 geometry_mode: str = "attention", contact_mode: str = "oracle",
                 graph_pooling: str = "mean"):
        super().__init__()
        if geometry_mode not in {"attention", "gnn"}:
            raise ValueError(f"unknown geometry mode {geometry_mode}")
        if contact_mode not in {"oracle", "predicted"}:
            raise ValueError(f"unknown contact mode {contact_mode}")
        self.frames = frames
        self.width = width
        self.geometry_mode = geometry_mode
        self.contact_mode = contact_mode
        self.fixed_geometry_scale: float | None = None
        self.register_buffer("abar", abar.detach().clone())
        self.register_buffer("token_mean", token_mean.detach().clone())
        self.register_buffer("token_scale", token_scale.detach().clone())
        self.input = nn.Conv1d(self.channels, width, 3, padding=1)
        self.frame = nn.Parameter(torch.randn(1, width, frames) * 0.02)
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.seed_output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, self.channels, 3, padding=1)
        )
        self.refinement = nn.ModuleList(
            ResidualBlock(width, width) for _ in range(refinement_blocks)
        )
        self.delta_output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, self.channels, 3, padding=1)
        )
        nn.init.zeros_(self.delta_output[-1].weight)
        nn.init.zeros_(self.delta_output[-1].bias)
        self.geometry_gate = nn.Parameter(torch.zeros(()))
        if geometry_mode == "attention":
            self.plane = nn.Sequential(nn.Linear(14, width), nn.SiLU(), nn.Linear(width, width))
            self.cross_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        else:
            self.point_condition = nn.Linear(width, 32)
            self.point_reference = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32))
            self.boundary_graph = ContactBoundaryGraph(32, 64, top_k=3, pooling=graph_pooling)
            self.graph_output = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))

    def initialize_pose(self, state: dict[str, torch.Tensor], train_pose_blocks: int = 2):
        """Warm start the first six channels exactly from a TemporalDenoiser."""
        with torch.no_grad():
            self.input.weight.zero_()
            self.input.weight[:, :6].copy_(state["input.weight"])
            self.input.bias.copy_(state["input.bias"])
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
            source_output = state["output.2.weight"]
            self.seed_output[-1].weight.zero_()
            self.seed_output[-1].bias.zero_()
            self.seed_output[-1].weight[:6].copy_(source_output)
            self.seed_output[-1].bias[:6].copy_(state["output.2.bias"])
            self.seed_output[0].load_state_dict({
                "weight": state["output.0.weight"], "bias": state["output.0.bias"]
            })
        # Preserve most of the established pose model while allowing its tail,
        # expanded input/output, and mechanics modules to adapt jointly.
        for parameter in self.condition.parameters():
            parameter.requires_grad_(False)
        frozen = max(0, len(self.blocks) - train_pose_blocks)
        for block in self.blocks[:frozen]:
            for parameter in block.parameters():
                parameter.requires_grad_(False)

    def _clean_estimate(self, noisy, step, epsilon):
        a = self.abar[step][:, None, None]
        return ((noisy - torch.sqrt(1 - a) * epsilon) / torch.sqrt(a)).clamp(-6, 6)

    def _geometry(self, clean, hidden, geometry, oracle_contact):
        physical = clean * self.token_scale + self.token_mean
        pose = physical[..., :6] + geometry["prior_token"]
        com, rotation = decode_increments(
            pose, geometry["observed_rotation"], geometry["observed_com"],
            geometry["radius"], True,
        )
        position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", geometry["reference"], rotation,
        )
        normal = torch.nn.functional.normalize(geometry["boundary_normal"], dim=-1)
        previous_com = torch.cat((geometry["observed_com"][:, None], com[:, :-1]), 1)
        velocity = (com - previous_com) / geometry["radius"][:, None, None].clamp_min(1e-6)
        normal_velocity = torch.einsum("bti,bmi->btm", velocity, normal)
        tangent = velocity[:, :, None] - normal_velocity[..., None] * normal[:, None]
        predicted_contact = torch.sigmoid(3.0 * physical[..., 6:12])
        contact = oracle_contact.to(clean.dtype) if self.contact_mode == "oracle" else predicted_contact
        impulse = torch.expm1(torch.relu(physical[..., 12:18])).clamp_max(20.0)
        if self.geometry_mode == "attention":
            relative = position[..., None, :] - geometry["boundary_point"][:, None, None]
            gap = torch.einsum("btnmi,bmi->btnm", relative, normal).amin(2)
            gap = gap / geometry["radius"][:, None, None].clamp_min(1e-6)
            relative_point = (
                geometry["boundary_point"][:, None] - com[:, :, None]
            ) / geometry["radius"][:, None, None, None].clamp_min(1e-6)
            mask_value = geometry["boundary_mask"][:, None].expand_as(gap).to(gap.dtype)
            token = torch.cat((
                normal[:, None].expand(-1, com.shape[1], -1, -1), relative_point,
                gap[..., None], normal_velocity[..., None], tangent,
                contact[..., None], impulse[..., None], mask_value[..., None],
            ), -1)
            batch, frames, planes, _ = token.shape
            key = self.plane(token.reshape(batch * frames, planes, -1))
            query = hidden.transpose(1, 2).reshape(batch * frames, 1, -1)
            mask = (~geometry["boundary_mask"][:, None].expand(-1, frames, -1)).reshape(
                batch * frames, planes
            )
            attended, _ = self.cross_attention(
                query, key, key, key_padding_mask=mask, need_weights=False,
            )
            return attended.reshape(batch, frames, -1).transpose(1, 2)
        reference = geometry["reference"] / geometry["radius"][:, None, None].clamp_min(1e-6)
        point_hidden = (
            self.point_condition(hidden.transpose(1, 2))[:, :, None]
            + self.point_reference(reference)[:, None]
        )
        message, _ = self.boundary_graph(
            point_hidden, position, geometry["radius"], geometry["boundary_point"],
            geometry["boundary_normal"], geometry["boundary_mask"], contact, impulse,
        )
        return self.graph_output(message).transpose(1, 2)

    def forward(self, noisy, step, condition, geometry, oracle_contact):
        time = timestep_embedding(step, self.width).to(noisy.dtype)
        context = self.condition(torch.cat((condition, time), -1))
        hidden = self.input(noisy.transpose(1, 2)) + self.frame
        for block in self.blocks:
            hidden = block(hidden, context)
        seed = self.seed_output(hidden).transpose(1, 2)
        clean = self._clean_estimate(noisy, step, seed)
        message = self._geometry(clean, hidden, geometry, oracle_contact)
        geometry_scale = (
            torch.tanh(self.geometry_gate)
            if self.fixed_geometry_scale is None else self.fixed_geometry_scale
        )
        refined = hidden + geometry_scale * message
        for block in self.refinement:
            refined = block(refined, context)
        delta = self.delta_output(refined).transpose(1, 2)
        return seed + delta


@torch.no_grad()
def sample_mechanics_ddim(model, condition, geometry, oracle_contact, shape,
                          steps, generator):
    x = torch.randn(shape, device=condition.device, generator=generator)
    for index in range(steps - 1, -1, -1):
        step = torch.full((shape[0],), index, device=condition.device, dtype=torch.long)
        epsilon = model(x, step, condition, geometry, oracle_contact)
        a = model.abar[index]
        clean = ((x - torch.sqrt(1 - a) * epsilon) / torch.sqrt(a)).clamp(-6, 6)
        if index:
            x = torch.sqrt(model.abar[index - 1]) * clean + torch.sqrt(
                1 - model.abar[index - 1]
            ) * epsilon
        else:
            x = clean
    return x
