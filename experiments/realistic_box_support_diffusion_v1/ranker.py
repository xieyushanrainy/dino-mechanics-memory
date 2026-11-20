from __future__ import annotations

import torch
from torch import nn


class CandidateRanker(nn.Module):
    """Observation-conditioned energy for a generated trajectory candidate."""

    def __init__(self, condition_dim: int = 128, physics_dim: int = 7):
        super().__init__()
        self.trajectory = nn.Sequential(
            nn.Conv1d(6, 64, 5, padding=2), nn.SiLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.SiLU(),
            nn.Conv1d(64, 64, 3, padding=1), nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(condition_dim + 64 * 3 + 10 + physics_dim),
            nn.Linear(condition_dim + 64 * 3 + 10 + physics_dim, 192), nn.SiLU(),
            nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 1),
        )

    def forward(self, condition, plane_features, plane_mask, candidate_token, physics_features):
        batch, samples, frames, channels = candidate_token.shape
        token = candidate_token.reshape(batch * samples, frames, channels).transpose(1, 2)
        hidden = self.trajectory(token)
        trajectory = torch.cat((hidden.mean(-1), hidden.amax(-1), hidden[..., -1]), -1)
        mask = plane_mask[..., None]
        plane_mean = (plane_features * mask).sum(1) / mask.sum(1).clamp_min(1)
        plane_max = plane_features.masked_fill(~mask, -torch.inf).amax(1)
        plane = torch.cat((plane_mean, plane_max), -1)
        context = torch.cat((condition, plane), -1)[:, None].expand(-1, samples, -1)
        features = torch.cat((
            context.reshape(batch * samples, -1), trajectory,
            physics_features.reshape(batch * samples, -1),
        ), -1)
        return self.head(features).reshape(batch, samples)

