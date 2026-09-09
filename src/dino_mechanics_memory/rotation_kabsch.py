from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .canonical_geometry import rotation_geodesic


def weighted_kabsch(source: Tensor, destination: Tensor, weight: Tensor) -> Tensor:
    """Differentiable proper row-vector rotation for [B,T,N,3] points."""
    weight = weight.clamp_min(1e-6)
    normalizer = weight.sum(2, keepdim=True).clamp_min(1e-6)
    source_centre = (source * weight[..., None]).sum(2, keepdim=True) / normalizer[..., None]
    destination_centre = (destination * weight[..., None]).sum(2, keepdim=True) / normalizer[..., None]
    source_centered = source - source_centre
    destination_centered = destination - destination_centre
    covariance = torch.einsum(
        "btni,btn,btnj->btij", source_centered, weight, destination_centered,
    )
    u, _, vh = torch.linalg.svd(covariance)
    correction = torch.ones(*covariance.shape[:-2], 3, device=source.device, dtype=source.dtype)
    correction[..., -1] = torch.where(
        torch.linalg.det(u @ vh) < 0, -1.0, 1.0,
    )
    return u @ torch.diag_embed(correction) @ vh


class PointwiseKabschRotation(nn.Module):
    """Small frozen-trunk adapter: point motion evidence -> weighted Kabsch."""

    contract_version = "pointwise_weighted_kabsch_rotation_v1"

    def __init__(self, physical_dim: int = 128, hidden_dim: int = 128, max_offset: float = 1.0):
        super().__init__()
        self.max_offset = float(max_offset)
        self.body = nn.Sequential(
            nn.LayerNorm(physical_dim + 7),
            nn.Linear(physical_dim + 7, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.motion = nn.Linear(hidden_dim, 3)
        self.confidence = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.motion.weight)
        nn.init.zeros_(self.motion.bias)
        nn.init.zeros_(self.confidence.weight)
        nn.init.zeros_(self.confidence.bias)

    def forward(
        self, physical_hidden: Tensor, reference_shape: Tensor,
        observed_step: Tensor, floor_gap: Tensor, point_mask: Tensor,
        radius: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        frames = physical_hidden.shape[1]
        normalized_reference = reference_shape / radius[:, None, None]
        normalized_step = observed_step / radius[:, None, None]
        features = torch.cat((
            physical_hidden,
            normalized_reference[:, None].expand(-1, frames, -1, -1),
            normalized_step[:, None].expand(-1, frames, -1, -1),
            floor_gap[..., None] / radius[:, None, None, None],
        ), -1)
        hidden = self.body(features)
        offset = self.max_offset * torch.tanh(self.motion(hidden))
        confidence = torch.sigmoid(self.confidence(hidden).squeeze(-1))
        confidence = confidence * point_mask[:, None].to(confidence.dtype)
        source = normalized_reference[:, None].expand_as(offset)
        destination = source + offset
        rotation = weighted_kabsch(source, destination, confidence)
        return rotation, offset, confidence


class Direct9DAbsoluteRotation(nn.Module):
    """Absolute per-frame 9D regression with no SVD in its training graph."""

    contract_version = "direct_9d_absolute_rotation_v1"

    def __init__(self, physical_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(physical_dim + 7),
            nn.Linear(physical_dim + 7, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.matrix = nn.Linear(hidden_dim, 9)
        nn.init.zeros_(self.matrix.weight)
        nn.init.zeros_(self.matrix.bias)
        with torch.no_grad():
            self.matrix.bias.copy_(torch.eye(3).reshape(-1))
        self.raw_matrix: Tensor | None = None

    @staticmethod
    def _project(raw: Tensor) -> Tensor:
        u, _, vh = torch.linalg.svd(raw)
        correction = torch.ones(
            *raw.shape[:-2], 3, device=raw.device, dtype=raw.dtype,
        )
        correction[..., -1] = torch.where(
            torch.linalg.det(u @ vh) < 0, -1.0, 1.0,
        )
        return u @ torch.diag_embed(correction) @ vh

    def forward(
        self, physical_hidden: Tensor, reference_shape: Tensor,
        observed_step: Tensor, floor_gap: Tensor, point_mask: Tensor,
        radius: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        frames = physical_hidden.shape[1]
        normalized_reference = reference_shape / radius[:, None, None]
        normalized_step = observed_step / radius[:, None, None]
        features = torch.cat((
            physical_hidden,
            normalized_reference[:, None].expand(-1, frames, -1, -1),
            normalized_step[:, None].expand(-1, frames, -1, -1),
            floor_gap[..., None] / radius[:, None, None, None],
        ), -1)
        hidden = self.body(features)
        weight = point_mask[:, None, :, None].to(hidden.dtype)
        pooled = (hidden * weight).sum(2) / weight.sum(2).clamp_min(1)
        raw = self.matrix(pooled).reshape(*pooled.shape[:-1], 3, 3)
        self.raw_matrix = raw

        # Valid rotations are needed by reconstruction and diagnostics, but
        # the direct head is trained only through raw_matrix below.
        projected = self._project(raw.detach())
        offset = torch.zeros(
            *physical_hidden.shape[:-1], 3,
            device=physical_hidden.device, dtype=physical_hidden.dtype,
        )
        confidence = point_mask[:, None].expand(-1, frames, -1).to(hidden.dtype)
        return projected, offset, confidence


@dataclass
class KabschRotationLoss:
    total: Tensor
    geodesic: Tensor
    key: Tensor


def kabsch_rotation_loss(
    predicted: Tensor, target: Tensor, valid: Tensor,
    key_horizons=(1, 8, 16, 30, 40, 59),
) -> KabschRotationLoss:
    error = rotation_geodesic(predicted, target) / torch.pi
    geodesic = (error * valid).sum() / valid.sum().clamp_min(1)
    indices = [horizon - 1 for horizon in key_horizons if horizon <= predicted.shape[1]]
    key_valid = valid[:, indices]
    key = (error[:, indices] * key_valid).sum() / key_valid.sum().clamp_min(1)
    return KabschRotationLoss(geodesic + 0.25 * key, geodesic, key)
