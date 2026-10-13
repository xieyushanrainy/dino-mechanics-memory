from __future__ import annotations

import math

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser


class PlaneSetEncoder(nn.Module):
    """Permutation-invariant, observation-conditioned attention over planes."""

    def __init__(self, token_dim: int, condition_dim: int, output_dim: int = 32):
        super().__init__()
        self.token = nn.Sequential(
            nn.LayerNorm(token_dim), nn.Linear(token_dim, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
        )
        self.query = nn.Linear(condition_dim, 64)
        self.value = nn.Linear(64, output_dim)

    def forward(self, token, mask, condition):
        hidden = self.token(token)
        query = self.query(condition)[:, None]
        logits = (hidden * query).sum(-1) / math.sqrt(hidden.shape[-1])
        logits = logits.masked_fill(~mask, -torch.inf)
        weight = torch.softmax(logits, -1)
        return (self.value(hidden) * weight[..., None]).sum(1)


class BoundaryConditionedDenoiser(nn.Module):
    def __init__(self, channels: int, condition_dim: int, frames: int, context_dim: int = 32):
        super().__init__()
        self.planes = PlaneSetEncoder(5, condition_dim, context_dim)
        self.denoiser = TemporalDenoiser(channels, condition_dim + context_dim, frames)

    def forward(self, noisy, step, condition, plane_token, plane_mask):
        context = self.planes(plane_token, plane_mask, condition)
        return self.denoiser(noisy, step, torch.cat((condition, context), -1))


class ProtectedBoundaryDenoiser(nn.Module):
    """Frozen floor generator plus a zero-initialized box-only residual."""

    def __init__(self, channels: int, condition_dim: int, frames: int, context_dim: int = 32,
                 residual_width: int = 192, residual_blocks: int = 6):
        super().__init__()
        self.planes = PlaneSetEncoder(5, condition_dim, context_dim)
        self.base = TemporalDenoiser(channels, condition_dim, frames)
        self.residual = TemporalDenoiser(
            channels, condition_dim + context_dim, frames,
            width=residual_width, blocks=residual_blocks,
        )
        nn.init.zeros_(self.residual.output[-1].weight)
        nn.init.zeros_(self.residual.output[-1].bias)

    def forward(self, noisy, step, condition, plane_token, plane_mask):
        boundary = self.planes(plane_token, plane_mask, condition)
        correction = self.residual(noisy, step, torch.cat((condition, boundary), -1))
        box_gate = (plane_mask.sum(-1) > 1).to(noisy.dtype)[:, None, None]
        return self.base(noisy, step, condition) + box_gate * correction


def initialize_from_floor(state: dict, condition_dim: int, frames: int, device):
    """Add a zero-connected plane context while preserving floor predictions."""
    model = BoundaryConditionedDenoiser(6, condition_dim, frames).to(device)
    old = state["model"]
    new = model.denoiser.state_dict()
    for key, value in old.items():
        if key != "condition.0.weight":
            new[key] = value.to(device)
    old_weight = old["condition.0.weight"].to(device)
    copied = torch.zeros_like(new["condition.0.weight"])
    width = model.denoiser.width
    copied[:, :condition_dim] = old_weight[:, :condition_dim]
    copied[:, condition_dim + 32:] = old_weight[:, condition_dim:condition_dim + width]
    new["condition.0.weight"] = copied
    model.denoiser.load_state_dict(new)
    return model


def initialize_protected_from_floor(state: dict, condition_dim: int, frames: int, device,
                                    compact: bool = False):
    size = {"residual_width": 96, "residual_blocks": 3} if compact else {}
    model = ProtectedBoundaryDenoiser(6, condition_dim, frames, **size).to(device)
    model.base.load_state_dict(state["model"])
    for parameter in model.base.parameters(): parameter.requires_grad_(False)
    return model


@torch.no_grad()
def sample_boundary_x0(model, abar, condition, plane_token, plane_mask, shape, generator):
    x = torch.randn(shape, device=condition.device, generator=generator)
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((shape[0],), index, device=condition.device, dtype=torch.long)
        clean = model(x, step, condition, plane_token, plane_mask).clamp(-6, 6)
        a = abar[index]
        epsilon = (x - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
        if index:
            x = torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon
        else:
            x = clean
    return x
