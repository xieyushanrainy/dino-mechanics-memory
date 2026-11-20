from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import ResidualBlock, timestep_embedding


class CoupledPathContactLatentDenoiser(nn.Module):
    """Jointly denoise motion, surface contact, and deformation mode."""

    def __init__(self, path_prior: nn.Module, latent_dim: int, condition_dim: int,
                 dino_dim: int, frames: int, width: int = 160, blocks: int = 6):
        super().__init__()
        self.path_prior = path_prior
        self.latent_dim = latent_dim
        self.width = width
        self.dino = nn.Sequential(
            nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 128), nn.SiLU(), nn.Linear(128, 64),
        )
        # noisy path/contact/latent plus the protected E1b clean-path proposal
        self.input = nn.Conv1d(6 + 7 + latent_dim + 6, width, 3, padding=1)
        self.frame = nn.Parameter(torch.randn(1, width, frames) * 0.02)
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + 64 + width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.norm = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU())
        self.path_residual = nn.Conv1d(width, 6, 3, padding=1)
        self.contact = nn.Conv1d(width, 7, 3, padding=1)
        self.latent = nn.Conv1d(width, latent_dim, 3, padding=1)
        nn.init.zeros_(self.path_residual.weight)
        nn.init.zeros_(self.path_residual.bias)
        for parameter in self.path_prior.parameters():
            parameter.requires_grad_(False)

    def forward(self, noisy_path, noisy_contact, noisy_latent, step, condition,
                plane_token, plane_mask, dino_global):
        with torch.no_grad():
            prior = self.path_prior(
                noisy_path, step, condition, plane_token, plane_mask, dino_global,
            ).clamp(-6, 6)
        visual = self.dino(dino_global)
        time = timestep_embedding(step, self.width).to(noisy_path.dtype)
        context = self.condition(torch.cat((condition, visual, time), -1))
        x = torch.cat((noisy_path, noisy_contact, noisy_latent, prior), -1).transpose(1, 2)
        x = self.input(x) + self.frame
        for block in self.blocks:
            x = block(x, context)
        x = self.norm(x)
        path = prior + self.path_residual(x).transpose(1, 2)
        contact = self.contact(x).transpose(1, 2)
        latent = self.latent(x).transpose(1, 2)
        return path, contact, latent


def decode_contact_state(normalized, mean, scale, reference, point_valid,
                         patch_temperature: float = 0.08):
    """Convert generated contact coordinates to a differentiable surface patch."""
    state = normalized * scale + mean
    active = state[..., 0].clamp(0, 1)
    anchor = state[..., 1:4].clamp(-2, 2)
    normal = F.normalize(state[..., 4:7], dim=-1, eps=1e-5)
    distance = torch.linalg.vector_norm(
        reference[:, None].float() - anchor[:, :, None], dim=-1,
    )
    logits = (-distance.square() / patch_temperature).masked_fill(
        ~point_valid[:, None], -1e4,
    )
    weight = torch.softmax(logits, -1)
    sequence = torch.cat((active[..., None], anchor, normal), -1)
    return sequence, weight, active, anchor, normal
