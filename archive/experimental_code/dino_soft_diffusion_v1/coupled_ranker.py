from __future__ import annotations
# Archived standalone experiment; E15d is the supported mixed diffusion path.

import torch
from torch import nn


class CoupledCandidateRanker(nn.Module):
    """Score complete path/contact/deformation candidates from observed evidence."""

    def __init__(self, feature_dim: int, width: int = 96):
        super().__init__()
        self.input = nn.Conv1d(feature_dim, width, 1)
        self.temporal = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, width, 3, padding=1),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, width, 3, padding=1),
        )
        self.attention = nn.Sequential(
            nn.Conv1d(width, width // 2, 1), nn.SiLU(), nn.Conv1d(width // 2, 1, 1),
        )
        self.output = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1),
        )

    def forward(self, sequence: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Return one score for every [episode, candidate, frame, feature] row."""
        shape = sequence.shape[:2]
        frames = sequence.shape[2]
        x = sequence.reshape(-1, frames, sequence.shape[-1]).transpose(1, 2)
        x = self.input(x)
        x = x + self.temporal(x)
        mask = valid[:, None].expand(-1, shape[1], -1).reshape(-1, frames)
        logits = self.attention(x).squeeze(1).masked_fill(~mask, -1e4)
        weight = torch.softmax(logits, -1)
        mean = (x * weight[:, None]).sum(-1)
        maximum = x.masked_fill(~mask[:, None], -torch.inf).amax(-1)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        return self.output(torch.cat((mean, maximum), -1)).reshape(*shape)


def feature_slice(cache: dict[str, torch.Tensor], mode: str) -> torch.Tensor:
    """Compose the registered ranker ablation without changing candidates."""
    parts = [cache["candidate"]]
    if mode in ("global", "local"):
        global_visual = cache["global_visual"][:, None, None].expand(
            -1, cache["candidate"].shape[1], cache["candidate"].shape[2], -1,
        )
        parts.append(global_visual)
    if mode == "local":
        parts.append(cache["local_visual"])
    return torch.cat(parts, -1)
