from __future__ import annotations

import math

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser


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
