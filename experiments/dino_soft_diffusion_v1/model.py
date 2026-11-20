from __future__ import annotations

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser
from experiments.realistic_box_support_diffusion_v1.model import ProtectedBoundaryDenoiser


class ProtectedDinoPathDenoiser(nn.Module):
    """Frozen C1 generator plus one continuous DINO-conditioned residual.

    There is deliberately no material classifier or hard route.  Rigid and soft
    examples pass through the same residual denoiser.
    """

    def __init__(
        self, base: ProtectedBoundaryDenoiser, channels: int, condition_dim: int,
        dino_dim: int, frames: int, dino_width: int = 64,
        residual_width: int = 128, residual_blocks: int = 4,
    ):
        super().__init__()
        self.base = base
        self.dino = nn.Sequential(
            nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 128), nn.SiLU(),
            nn.Linear(128, dino_width),
        )
        self.residual = TemporalDenoiser(
            channels, condition_dim + dino_width, frames,
            width=residual_width, blocks=residual_blocks,
        )
        nn.init.zeros_(self.residual.output[-1].weight)
        nn.init.zeros_(self.residual.output[-1].bias)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, noisy, step, condition, plane_token, plane_mask, dino_global):
        with torch.no_grad():
            reference = self.base(noisy, step, condition, plane_token, plane_mask)
        dino = self.dino(dino_global)
        correction = self.residual(noisy, step, torch.cat((condition, dino), -1))
        return reference + correction


def load_c1(checkpoint: dict, condition_dim: int, frames: int, device) -> ProtectedBoundaryDenoiser:
    base = ProtectedBoundaryDenoiser(6, condition_dim, frames).to(device)
    base.load_state_dict(checkpoint["model"])
    base.eval()
    return base


@torch.no_grad()
def sample_x0(
    model, abar, condition, plane_token, plane_mask, dino_global, shape, generator,
):
    x = torch.randn(shape, device=condition.device, generator=generator)
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((shape[0],), index, device=condition.device, dtype=torch.long)
        clean = model(
            x, step, condition, plane_token, plane_mask, dino_global,
        ).clamp(-6, 6)
        a = abar[index]
        epsilon = (x - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
        if index:
            x = torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon
        else:
            x = clean
    return x
