from __future__ import annotations
# Archived standalone experiment; E15d is the supported mixed diffusion path.

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import ResidualBlock, timestep_embedding

from .contact_model import ContactDeformationAutoencoder
from .patch_wrench_generation import (
    PATCH_WRENCH_DIM,
    DynamicPointPressureDecoder,
    GeometryWrenchFeedback,
)


PATH_DIM = 6
CONTACT_DIM = 7
LATENT_DIM = 24
STATE_DIM = PATH_DIM + CONTACT_DIM + LATENT_DIM + PATCH_WRENCH_DIM


class BoundarySetEncoder(nn.Module):
    """Encode a masked, unordered set of observation-relative boundary planes."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.plane = nn.Sequential(
            nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
        )
        self.output = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width),
        )

    def forward(self, plane_features: torch.Tensor, plane_mask: torch.Tensor) -> torch.Tensor:
        encoded = self.plane(plane_features.float())
        mask = plane_mask[..., None]
        mean = (encoded * mask).sum(1) / mask.sum(1).clamp_min(1)
        maximum = encoded.masked_fill(~mask, -torch.inf).amax(1)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        return self.output(torch.cat((mean, maximum), -1))


class DirectJointDenoiser(nn.Module):
    """Predict the complete clean physics state without a generative path prior."""

    def __init__(self, condition_dim: int, dino_dim: int, frames: int,
                 width: int = 192, blocks: int = 8):
        super().__init__()
        self.width = width
        self.dino = nn.Sequential(
            nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 128), nn.SiLU(),
            nn.Linear(128, 64),
        )
        self.boundary = BoundarySetEncoder(64)
        self.condition = nn.Sequential(
            nn.LayerNorm(condition_dim), nn.Linear(condition_dim, 128), nn.SiLU(),
            nn.Linear(128, 96),
        )
        self.context = nn.Sequential(
            nn.Linear(96 + 64 + 64 + width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.input = nn.Conv1d(STATE_DIM, width, 3, padding=1)
        self.frame = nn.Parameter(torch.randn(1, width, frames) * 0.02)
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, STATE_DIM, 3, padding=1),
        )

    def forward(self, noisy_state: torch.Tensor, step: torch.Tensor,
                trunk_condition: torch.Tensor, dino_global: torch.Tensor,
                plane_features: torch.Tensor, plane_mask: torch.Tensor) -> torch.Tensor:
        time = timestep_embedding(step, self.width).to(noisy_state.dtype)
        context = self.context(torch.cat((
            self.condition(trunk_condition.float()),
            self.dino(dino_global.float()),
            self.boundary(plane_features, plane_mask), time,
        ), -1))
        x = self.input(noisy_state.transpose(1, 2)) + self.frame
        for block in self.blocks:
            x = block(x, context)
        return self.output(x).transpose(1, 2)


class ConsolidatedPhysicsDiffusion(nn.Module):
    """All learned layers after the non-generative GNN trunk in one module."""

    def __init__(self, condition_dim: int, dino_dim: int, point_dino_dim: int,
                 frames: int, latent_dim: int = LATENT_DIM):
        super().__init__()
        if latent_dim != LATENT_DIM:
            raise ValueError(f"consolidated state expects latent_dim={LATENT_DIM}")
        self.deformation = ContactDeformationAutoencoder(latent_dim)
        self.denoiser = DirectJointDenoiser(condition_dim, dino_dim, frames)
        self.pressure = DynamicPointPressureDecoder(point_dino_dim)
        self.mechanics_feedback = GeometryWrenchFeedback()

    def denoise(self, noisy_state: torch.Tensor, step: torch.Tensor,
                trunk_condition: torch.Tensor, dino_global: torch.Tensor,
                plane_features: torch.Tensor, plane_mask: torch.Tensor) -> torch.Tensor:
        return self.denoiser(
            noisy_state, step, trunk_condition, dino_global, plane_features, plane_mask,
        )

    @staticmethod
    def split_state(state: torch.Tensor):
        path = state[..., :PATH_DIM]
        contact = state[..., PATH_DIM:PATH_DIM + CONTACT_DIM]
        latent_start = PATH_DIM + CONTACT_DIM
        latent = state[..., latent_start:latent_start + LATENT_DIM]
        patch = state[..., latent_start + LATENT_DIM:]
        return path, contact, latent, patch

    @staticmethod
    def join_state(path: torch.Tensor, contact: torch.Tensor,
                   latent: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
        return torch.cat((path, contact, latent, patch), -1)

