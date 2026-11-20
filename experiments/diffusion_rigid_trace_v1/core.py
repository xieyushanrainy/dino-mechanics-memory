from __future__ import annotations

import math

import torch
from torch import nn


def hat(w: torch.Tensor) -> torch.Tensor:
    x, y, z = w.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
        *w.shape[:-1], 3, 3
    )


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """Exponential map for row-vector rotation matrices."""
    theta = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
    k = hat(w)
    theta2 = theta.square()
    a = torch.where(theta > 1e-4, torch.sin(theta) / theta, 1 - theta2 / 6)
    b = torch.where(
        theta > 1e-4,
        (1 - torch.cos(theta)) / theta2,
        0.5 - theta2 / 24,
    )
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(*w.shape[:-1], 3, 3)
    # Rodrigues gives the column-vector matrix. Transpose for this repository's
    # p @ R convention.
    return (eye + a[..., None] * k + b[..., None] * (k @ k)).transpose(-1, -2)


def so3_log(rotation: torch.Tensor) -> torch.Tensor:
    """Logarithm map inverse to :func:`so3_exp` away from pi."""
    # Convert row-vector convention to the conventional column-vector matrix.
    r = rotation.transpose(-1, -2)
    cosine = ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    theta = torch.acos(cosine)
    vee = torch.stack(
        (r[..., 2, 1] - r[..., 1, 2],
         r[..., 0, 2] - r[..., 2, 0],
         r[..., 1, 0] - r[..., 0, 1]), -1
    )
    scale = torch.where(
        theta > 1e-4,
        theta / (2 * torch.sin(theta).clamp_min(1e-7)),
        0.5 + theta.square() / 12,
    )
    return vee * scale[..., None]


def encode_increments(
    observed_rotation: torch.Tensor,
    rotation: torch.Tensor,
    observed_com: torch.Tensor,
    com: torch.Tensor,
    radius: torch.Tensor,
    se3: bool,
) -> torch.Tensor:
    """Encode future poses as local frame-to-frame rotation and COM increments."""
    previous_r = torch.cat((observed_rotation[:, None], rotation[:, :-1]), 1)
    delta_r = previous_r.transpose(-1, -2) @ rotation
    omega = so3_log(delta_r)
    if not se3:
        return omega
    previous_c = torch.cat((observed_com[:, None], com[:, :-1]), 1)
    delta_c = (com - previous_c) / radius[:, None, None].clamp_min(1e-6)
    return torch.cat((delta_c, omega), -1)


def decode_increments(
    tokens: torch.Tensor,
    observed_rotation: torch.Tensor,
    observed_com: torch.Tensor,
    radius: torch.Tensor,
    se3: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate tokens into COM and row-vector rotation trajectories."""
    if se3:
        delta_c, omega = tokens[..., :3], tokens[..., 3:]
    else:
        omega = tokens
        delta_c = torch.zeros_like(omega)
    rotations, coms = [], []
    r, c = observed_rotation, observed_com
    for frame in range(tokens.shape[-2]):
        r = r @ so3_exp(omega[..., frame, :])
        c = c + delta_c[..., frame, :] * radius[..., None]
        rotations.append(r)
        coms.append(c)
    return torch.stack(coms, -2), torch.stack(rotations, -3)


def timestep_embedding(t: torch.Tensor, width: int) -> torch.Tensor:
    half = width // 2
    frequency = torch.exp(
        -math.log(10_000) * torch.arange(half, device=t.device) / max(half - 1, 1)
    )
    angle = t.float()[:, None] * frequency[None]
    out = torch.cat((torch.sin(angle), torch.cos(angle)), -1)
    return torch.nn.functional.pad(out, (0, width - out.shape[-1]))


class ResidualBlock(nn.Module):
    def __init__(self, width: int, conditioning: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, width)
        self.conv1 = nn.Conv1d(width, width, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, width)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1)
        self.film = nn.Linear(conditioning, width * 2)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(condition).chunk(2, -1)
        y = self.conv1(torch.nn.functional.silu(self.norm1(x)))
        y = self.norm2(y) * (1 + scale[..., None]) + shift[..., None]
        return x + self.conv2(torch.nn.functional.silu(y))


class TemporalDenoiser(nn.Module):
    def __init__(self, channels: int, condition_dim: int, frames: int,
                 width: int = 192, blocks: int = 6):
        super().__init__()
        self.channels = channels
        self.frames = frames
        self.width = width
        self.input = nn.Conv1d(channels, width, 3, padding=1)
        self.frame = nn.Parameter(torch.randn(1, width, frames) * 0.02)
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, channels, 3, padding=1)
        )

    def forward(self, noisy: torch.Tensor, step: torch.Tensor,
                condition: torch.Tensor) -> torch.Tensor:
        time = timestep_embedding(step, self.width).to(noisy.dtype)
        context = self.condition(torch.cat((condition, time), -1))
        x = self.input(noisy.transpose(1, 2)) + self.frame
        for block in self.blocks:
            x = block(x, context)
        return self.output(x).transpose(1, 2)


def cosine_schedule(steps: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(0, steps, steps + 1, device=device)
    cumulative = torch.cos(((x / steps + 0.008) / 1.008) * math.pi / 2).square()
    cumulative = cumulative / cumulative[0]
    beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-5, 0.999)
    alpha = 1 - beta
    return beta, torch.cumprod(alpha, 0)


@torch.no_grad()
def sample_ddpm(model: TemporalDenoiser, condition: torch.Tensor, shape: tuple[int, ...],
                steps: int, generator: torch.Generator) -> torch.Tensor:
    """Deterministic DDIM sampling from a model trained with the DDPM objective.

    The earlier ancestral sampler injected beta-scale noise at every reverse step.
    For incremental rotations that noise compounds during integration and can turn
    a numerically ordinary token error into a violent trajectory spike. Eta=0 DDIM
    isolates modelled diversity in the initial draw and avoids that extra source.
    """
    device = condition.device
    _, abar = cosine_schedule(steps, device)
    x = torch.randn(shape, device=device, generator=generator)
    for index in range(steps - 1, -1, -1):
        t = torch.full((shape[0],), index, device=device, dtype=torch.long)
        epsilon = model(x, t, condition)
        clean = (x - torch.sqrt(1 - abar[index]) * epsilon) / torch.sqrt(abar[index])
        clean = clean.clamp(-6, 6)
        if index:
            x = torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon
        else:
            x = clean
    return x
