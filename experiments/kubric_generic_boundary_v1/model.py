from __future__ import annotations

import math

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import (
    ResidualBlock,
    TemporalDenoiser,
    timestep_embedding,
)


class ColliderSetEncoder(nn.Module):
    """Permutation-invariant attention pool over plane and object colliders."""

    def __init__(self, token_dim: int, condition_dim: int, output_dim: int = 32,
                 hidden_dim: int = 64):
        super().__init__()
        self.token = nn.Sequential(
            nn.LayerNorm(token_dim), nn.Linear(token_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.query = nn.Linear(condition_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, output_dim)

    def forward(self, token, mask, condition):
        hidden = self.token(token)
        query = self.query(condition)[:, None]
        logits = (hidden * query).sum(-1) / math.sqrt(hidden.shape[-1])
        logits = logits.masked_fill(~mask, -torch.inf)
        weight = torch.softmax(logits, -1)
        return (self.value(hidden) * weight[..., None]).sum(1)


class MultiObjectPointCloudEncoder(nn.Module):
    """Hierarchical set encoder: points within objects, then objects in scene."""

    def __init__(self, point_dim: int, condition_dim: int, output_dim: int = 32,
                 hidden_dim: int = 64):
        super().__init__()
        self.point = nn.Sequential(
            nn.LayerNorm(point_dim), nn.Linear(point_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.query = nn.Linear(condition_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, output_dim)

    def forward(self, points, point_mask, object_mask, condition):
        hidden = self.point(points)
        hidden = hidden.masked_fill(~point_mask[..., None], -torch.inf)
        objects = hidden.amax(2)
        objects = torch.where(object_mask[..., None], objects, torch.zeros_like(objects))
        query = self.query(condition)[:, None]
        logits = (objects * query).sum(-1) / math.sqrt(objects.shape[-1])
        logits = logits.masked_fill(~object_mask, -torch.inf)
        weight = torch.softmax(logits, -1)
        return (self.value(objects) * weight[..., None]).sum(1)


class GenericColliderDenoiser(nn.Module):
    def __init__(self, channels: int, condition_dim: int, frames: int,
                 collider_dim: int = 14, point_dim: int = 10,
                 context_dim: int = 32):
        super().__init__()
        self.collider = ColliderSetEncoder(collider_dim, condition_dim, context_dim)
        self.scene = MultiObjectPointCloudEncoder(
            point_dim, condition_dim, context_dim,
        )
        self.denoiser = TemporalDenoiser(
            channels, condition_dim + 2 * context_dim, frames,
        )

    def forward(self, noisy, step, condition, collider_token, collider_mask,
                scene_points, scene_point_mask, scene_object_mask):
        boundary = self.collider(collider_token, collider_mask, condition)
        scene = self.scene(
            scene_points, scene_point_mask, scene_object_mask, condition,
        )
        return self.denoiser(
            noisy, step, torch.cat((condition, boundary, scene), -1),
        )


def initialize_from_shared(state, condition_dim, frames, device,
                           collider_dim=14, point_dim=10, context_dim=32):
    """Zero-connect collider context so initial outputs exactly match shared v1."""
    model = GenericColliderDenoiser(
        6, condition_dim, frames, collider_dim, point_dim, context_dim,
    ).to(device)
    old, new = state["model"], model.denoiser.state_dict()
    for key, value in old.items():
        if key != "condition.0.weight":
            new[key] = value.to(device)
    old_weight = old["condition.0.weight"].to(device)
    new_weight = torch.zeros_like(new["condition.0.weight"])
    width = model.denoiser.width
    new_weight[:, :condition_dim] = old_weight[:, :condition_dim]
    new_weight[:, condition_dim + 2 * context_dim:] = old_weight[:, condition_dim:condition_dim + width]
    new["condition.0.weight"] = new_weight
    model.denoiser.load_state_dict(new)
    return model


class ProtectedSceneResidualDenoiser(nn.Module):
    """Frozen floor generator plus a gated, zero-initialized scene correction."""

    def __init__(self, channels: int, condition_dim: int, frames: int,
                 collider_dim: int = 14, point_dim: int = 10,
                 context_dim: int = 32):
        super().__init__()
        self.collider = ColliderSetEncoder(collider_dim, condition_dim, context_dim)
        self.scene = MultiObjectPointCloudEncoder(
            point_dim, condition_dim, context_dim,
        )
        self.base = TemporalDenoiser(channels, condition_dim, frames)
        self.residual = TemporalDenoiser(
            channels, condition_dim + 2 * context_dim, frames,
            width=96, blocks=3,
        )
        self.interaction_gate = nn.Sequential(
            nn.LayerNorm(condition_dim + 2 * context_dim),
            nn.Linear(condition_dim + 2 * context_dim, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )
        torch.nn.init.zeros_(self.residual.output[-1].weight)
        torch.nn.init.zeros_(self.residual.output[-1].bias)

    def context(self, condition, collider_token, collider_mask, scene_points,
                scene_point_mask, scene_object_mask):
        boundary = self.collider(collider_token, collider_mask, condition)
        scene = self.scene(
            scene_points, scene_point_mask, scene_object_mask, condition,
        )
        return torch.cat((condition, boundary, scene), -1)

    def forward(self, noisy, step, condition, collider_token, collider_mask,
                scene_points, scene_point_mask, scene_object_mask,
                return_gate=False):
        context = self.context(
            condition, collider_token, collider_mask, scene_points,
            scene_point_mask, scene_object_mask,
        )
        gate_logit = self.interaction_gate(context).squeeze(-1)
        output = (self.base(noisy, step, condition)
                  + gate_logit.sigmoid()[:, None, None]
                  * self.residual(noisy, step, context))
        return (output, gate_logit) if return_gate else output


def initialize_protected_from_shared(state, condition_dim, frames, device,
                                     collider_dim=14, point_dim=10,
                                     context_dim=32):
    model = ProtectedSceneResidualDenoiser(
        6, condition_dim, frames, collider_dim, point_dim, context_dim,
    ).to(device)
    model.base.load_state_dict(state["model"])
    for parameter in model.base.parameters():
        parameter.requires_grad_(False)
    return model


class TemporalMultiObjectPointCloudEncoder(nn.Module):
    """Constant-velocity point geometry pooled separately for every future step."""

    def __init__(self, point_dim: int, condition_dim: int, frames: int,
                 output_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.frames = frames
        self.point = nn.Sequential(
            nn.LayerNorm(point_dim), nn.Linear(point_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.query = nn.Linear(condition_dim, hidden_dim)
        self.frame = nn.Parameter(torch.randn(1, 1, frames, hidden_dim) * 0.02)
        self.value = nn.Linear(hidden_dim, output_dim)

    def forward(self, points, point_mask, object_mask, condition):
        target = points[..., 9:10] * point_mask[..., None]
        target_velocity = (points[..., 3:6] * target).sum((1, 2))
        target_velocity = target_velocity / target.sum((1, 2)).clamp_min(1)
        relative_velocity = points[..., 3:6] - target_velocity[:, None, None]
        time = torch.arange(
            1, self.frames + 1, device=points.device, dtype=points.dtype,
        )
        position = (points[..., :3, None]
                    + relative_velocity[..., None] * time[None, None, None, None])
        static = points[..., 3:].unsqueeze(-2).expand(-1, -1, -1, self.frames, -1)
        feature = torch.cat((position.movedim(-1, -2), static), -1)
        hidden = self.point(feature)
        hidden = hidden.masked_fill(~point_mask[..., None, None], -torch.inf)
        objects = hidden.amax(2)  # [batch, objects, frames, hidden]
        objects = torch.where(
            object_mask[..., None, None], objects, torch.zeros_like(objects),
        )
        query = self.query(condition)[:, None, None] + self.frame
        logits = (objects * query).sum(-1) / math.sqrt(objects.shape[-1])
        logits = logits.masked_fill(~object_mask[..., None], -torch.inf)
        weight = torch.softmax(logits, 1)
        return (self.value(objects) * weight[..., None]).sum(1)


class TemporalContextResidual(nn.Module):
    def __init__(self, channels, condition_dim, frames, temporal_dim=32,
                 width=96, blocks=3):
        super().__init__()
        self.input = nn.Conv1d(channels, width, 3, padding=1)
        self.frame = nn.Parameter(torch.randn(1, width, frames) * 0.02)
        self.temporal = nn.Linear(temporal_dim, width)
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, channels, 3, padding=1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, noisy, step, condition, temporal):
        time = timestep_embedding(step, self.frame.shape[1]).to(noisy.dtype)
        context = self.condition(torch.cat((condition, time), -1))
        x = (self.input(noisy.transpose(1, 2)) + self.frame
             + self.temporal(temporal).transpose(1, 2))
        for block in self.blocks:
            x = block(x, context)
        return self.output(x).transpose(1, 2)


class ProtectedTemporalSceneDenoiser(nn.Module):
    """Frozen floor generator with frame-aligned multi-object geometry residual."""

    def __init__(self, channels: int, condition_dim: int, frames: int,
                 collider_dim: int = 14, point_dim: int = 10,
                 context_dim: int = 32):
        super().__init__()
        self.collider = ColliderSetEncoder(collider_dim, condition_dim, context_dim)
        self.scene = MultiObjectPointCloudEncoder(point_dim, condition_dim, context_dim)
        self.temporal_scene = TemporalMultiObjectPointCloudEncoder(
            point_dim, condition_dim, frames, context_dim,
        )
        self.base = TemporalDenoiser(channels, condition_dim, frames)
        global_dim = condition_dim + 2 * context_dim
        self.residual = TemporalContextResidual(
            channels, global_dim, frames, context_dim,
        )
        self.interaction_gate = nn.Sequential(
            nn.LayerNorm(global_dim), nn.Linear(global_dim, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, noisy, step, condition, collider_token, collider_mask,
                scene_points, scene_point_mask, scene_object_mask,
                return_gate=False):
        boundary = self.collider(collider_token, collider_mask, condition)
        scene = self.scene(scene_points, scene_point_mask, scene_object_mask, condition)
        global_context = torch.cat((condition, boundary, scene), -1)
        temporal = self.temporal_scene(
            scene_points, scene_point_mask, scene_object_mask, condition,
        )
        gate_logit = self.interaction_gate(global_context).squeeze(-1)
        output = (self.base(noisy, step, condition)
                  + gate_logit.sigmoid()[:, None, None]
                  * self.residual(noisy, step, global_context, temporal))
        return (output, gate_logit) if return_gate else output


def initialize_temporal_from_shared(state, condition_dim, frames, device,
                                    collider_dim=14, point_dim=10,
                                    context_dim=32):
    model = ProtectedTemporalSceneDenoiser(
        6, condition_dim, frames, collider_dim, point_dim, context_dim,
    ).to(device)
    model.base.load_state_dict(state["model"])
    for parameter in model.base.parameters():
        parameter.requires_grad_(False)
    return model


class ProtectedContactTimingDenoiser(nn.Module):
    """Frozen floor generator corrected by a predicted contact-timing plan."""

    def __init__(self, channels: int, condition_dim: int, frames: int,
                 collider_dim: int = 14, point_dim: int = 10,
                 context_dim: int = 32):
        super().__init__()
        self.collider = ColliderSetEncoder(collider_dim, condition_dim, context_dim)
        self.scene = MultiObjectPointCloudEncoder(point_dim, condition_dim, context_dim)
        self.temporal_scene = TemporalMultiObjectPointCloudEncoder(
            point_dim, condition_dim, frames, context_dim,
        )
        self.contact_head = nn.Linear(context_dim, 1)
        self.base = TemporalDenoiser(channels, condition_dim, frames)
        global_dim = condition_dim + 2 * context_dim
        self.residual = TemporalContextResidual(
            channels, global_dim, frames, context_dim + 1,
        )

    def forward(self, noisy, step, condition, collider_token, collider_mask,
                scene_points, scene_point_mask, scene_object_mask,
                return_gate=False):
        boundary = self.collider(collider_token, collider_mask, condition)
        scene = self.scene(scene_points, scene_point_mask, scene_object_mask, condition)
        global_context = torch.cat((condition, boundary, scene), -1)
        # The contact plan cannot read the oracle/predicted floor-support plan.
        contact_condition = torch.cat((condition[..., :-5], torch.zeros_like(condition[..., -5:])), -1)
        temporal = self.temporal_scene(
            scene_points, scene_point_mask, scene_object_mask, contact_condition,
        )
        contact_logit = self.contact_head(temporal).squeeze(-1)
        contact_probability = contact_logit.sigmoid()
        temporal = torch.cat((temporal, contact_probability[..., None]), -1)
        gate_logit = contact_logit.amax(-1)
        output = (self.base(noisy, step, condition)
                  + gate_logit.sigmoid()[:, None, None]
                  * self.residual(noisy, step, global_context, temporal))
        if return_gate:
            return output, gate_logit, contact_logit
        return output


def initialize_contact_timing_from_shared(state, condition_dim, frames, device,
                                          collider_dim=14, point_dim=10,
                                          context_dim=32):
    model = ProtectedContactTimingDenoiser(
        6, condition_dim, frames, collider_dim, point_dim, context_dim,
    ).to(device)
    model.base.load_state_dict(state["model"])
    for parameter in model.base.parameters():
        parameter.requires_grad_(False)
    return model


class ProtectedTangentialSceneDenoiser(ProtectedSceneResidualDenoiser):
    """G2 residual constrained to horizontal COM increments only."""

    def forward(self, noisy, step, condition, collider_token, collider_mask,
                scene_points, scene_point_mask, scene_object_mask,
                return_gate=False):
        context = self.context(
            condition, collider_token, collider_mask, scene_points,
            scene_point_mask, scene_object_mask,
        )
        gate_logit = self.interaction_gate(context).squeeze(-1)
        correction = self.residual(noisy, step, context)
        mask = correction.new_tensor([0, 0, 0, 1, 1, 0])[None, None]
        output = (self.base(noisy, step, condition)
                  + gate_logit.sigmoid()[:, None, None] * correction * mask)
        return (output, gate_logit) if return_gate else output


def initialize_tangential_from_shared(state, condition_dim, frames, device,
                                      collider_dim=14, point_dim=10,
                                      context_dim=32):
    model = ProtectedTangentialSceneDenoiser(
        6, condition_dim, frames, collider_dim, point_dim, context_dim,
    ).to(device)
    model.base.load_state_dict(state["model"])
    for parameter in model.base.parameters():
        parameter.requires_grad_(False)
    return model


class ProtectedRestMaskedTangentialDenoiser(ProtectedSceneResidualDenoiser):
    """Tangential correction only before the inferred support/rest onset."""

    def forward(self, noisy, step, condition, collider_token, collider_mask,
                scene_points, scene_point_mask, scene_object_mask,
                return_gate=False):
        context = self.context(
            condition, collider_token, collider_mask, scene_points,
            scene_point_mask, scene_object_mask,
        )
        gate_logit = self.interaction_gate(context).squeeze(-1)
        correction = self.residual(noisy, step, context)
        channel_mask = correction.new_tensor([0, 0, 0, 1, 1, 0])[None, None]
        event = condition[..., -2].clamp(0, 1)
        onset = condition[..., -1].clamp(0, 1)
        frame = torch.arange(
            correction.shape[1], device=correction.device, dtype=correction.dtype,
        ) / max(correction.shape[1] - 1, 1)
        before_onset = (frame[None] < onset[:, None]).to(correction.dtype)
        motion_mask = 1 - event[:, None] + event[:, None] * before_onset
        output = (self.base(noisy, step, condition)
                  + gate_logit.sigmoid()[:, None, None] * correction
                  * channel_mask * motion_mask[..., None])
        return (output, gate_logit) if return_gate else output


def initialize_rest_masked_from_shared(state, condition_dim, frames, device,
                                       collider_dim=14, point_dim=10,
                                       context_dim=32):
    model = ProtectedRestMaskedTangentialDenoiser(
        6, condition_dim, frames, collider_dim, point_dim, context_dim,
    ).to(device)
    model.base.load_state_dict(state["model"])
    for parameter in model.base.parameters():
        parameter.requires_grad_(False)
    return model
