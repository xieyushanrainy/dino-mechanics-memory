from __future__ import annotations

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import (
    ResidualBlock,
    cosine_schedule,
    timestep_embedding,
)


def boundary_tokens(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-plane tokens in object-radius units and their validity mask."""
    normal = torch.nn.functional.normalize(batch["physics_boundary_normal"], dim=-1)
    relative_point = (
        batch["physics_boundary_point"] - batch["observed_com"][:, None]
    ) / batch["radius"][:, None, None].clamp_min(1e-6)
    mask = batch["physics_boundary_mask"]
    token = torch.cat((normal, relative_point, mask[..., None].to(normal.dtype)), -1)
    return token, mask


def contact_labels(batch: dict[str, torch.Tensor], threshold: float = 0.02) -> torch.Tensor:
    """Seven-state GT plan: free flight, then closest active padded plane slot."""
    position = batch["com"][:, :, None] + torch.einsum(
        "bni,btij->btnj", batch["physics_reference"], batch["rotation"]
    )
    normal = torch.nn.functional.normalize(batch["physics_boundary_normal"], dim=-1)
    relative = position[:, :, :, None] - batch["physics_boundary_point"][:, None, None]
    distance = (relative * normal[:, None, None]).sum(-1)
    distance = distance / batch["radius"][:, None, None, None].clamp_min(1e-6)
    minimum = distance.amin(2).masked_fill(
        ~batch["physics_boundary_mask"][:, None], torch.inf
    )
    closest = minimum.argmin(-1) + 1
    label = torch.where(minimum.amin(-1) <= threshold, closest, torch.zeros_like(closest))
    return torch.where(batch["valid"], label, torch.zeros_like(label))


class ContextDenoiser(nn.Module):
    """Temporal denoiser with optional contact tokens and plane cross-attention."""

    def __init__(
        self,
        channels: int,
        condition_dim: int,
        frames: int,
        width: int = 128,
        blocks: int = 4,
        contact_channels: int = 0,
        use_boundary_attention: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.frames = frames
        self.width = width
        self.contact_channels = contact_channels
        self.use_boundary_attention = use_boundary_attention
        self.input = nn.Conv1d(channels, width, 3, padding=1)
        self.frame = nn.Parameter(torch.randn(1, width, frames) * 0.02)
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.contact = nn.Linear(contact_channels, width) if contact_channels else None
        if use_boundary_attention:
            self.boundary = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width))
            self.cross_attention = nn.MultiheadAttention(width, 4, batch_first=True)
            # A zero gate makes this an exact no-op when adding the module to a
            # pretrained unconditional denoiser; geometry is learned gradually.
            self.cross_gate = nn.Parameter(torch.zeros(()))
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, channels, 3, padding=1)
        )

    def forward(
        self,
        noisy: torch.Tensor,
        step: torch.Tensor,
        condition: torch.Tensor,
        planes: torch.Tensor | None = None,
        plane_mask: torch.Tensor | None = None,
        contact: torch.Tensor | None = None,
    ) -> torch.Tensor:
        time = timestep_embedding(step, self.width).to(noisy.dtype)
        context = self.condition(torch.cat((condition, time), -1))
        x = self.input(noisy.transpose(1, 2)) + self.frame
        if self.contact is not None:
            if contact is None:
                raise ValueError("contact conditioning is required")
            x = x + self.contact(contact).transpose(1, 2)
        if self.use_boundary_attention:
            if planes is None or plane_mask is None:
                raise ValueError("boundary tokens and mask are required")
            query = x.transpose(1, 2)
            key = self.boundary(planes)
            attended, _ = self.cross_attention(
                query, key, key, key_padding_mask=~plane_mask, need_weights=False
            )
            x = (query + torch.tanh(self.cross_gate) * attended).transpose(1, 2)
        for block in self.blocks:
            x = block(x, context)
        return self.output(x).transpose(1, 2)


@torch.no_grad()
def sample_context_ddim(
    model: ContextDenoiser,
    condition: torch.Tensor,
    shape: tuple[int, ...],
    steps: int,
    generator: torch.Generator,
    planes: torch.Tensor | None = None,
    plane_mask: torch.Tensor | None = None,
    contact: torch.Tensor | None = None,
) -> torch.Tensor:
    _, abar = cosine_schedule(steps, condition.device)
    x = torch.randn(shape, device=condition.device, generator=generator)
    for index in range(steps - 1, -1, -1):
        t = torch.full((shape[0],), index, device=condition.device, dtype=torch.long)
        epsilon = model(x, t, condition, planes, plane_mask, contact)
        clean = (x - torch.sqrt(1 - abar[index]) * epsilon) / torch.sqrt(abar[index])
        clean = clean.clamp(-6, 6)
        if index:
            x = torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon
        else:
            x = clean
    return x
