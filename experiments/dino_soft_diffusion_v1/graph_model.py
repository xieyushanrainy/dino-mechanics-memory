from __future__ import annotations

import torch
from torch import nn


def apply_last(module: nn.Module, value: torch.Tensor) -> torch.Tensor:
    """Apply an MLP to the last axis without MPS four-dimensional Linear."""
    shape = value.shape
    return module(value.reshape(-1, shape[-1])).reshape(*shape[:-1], -1)


def multiscale_knn(reference: torch.Tensor, valid: torch.Tensor,
                   short_k: int = 8, long_k: int = 24) -> tuple[torch.Tensor, torch.Tensor]:
    """Return deterministic canonical-space neighbours at two spatial scales."""
    distance = torch.cdist(reference.float(), reference.float())
    pair_valid = valid[:, :, None] & valid[:, None, :]
    distance = distance.masked_fill(~pair_valid, torch.inf)
    eye = torch.eye(reference.shape[1], device=reference.device, dtype=torch.bool)[None]
    distance = distance.masked_fill(eye, torch.inf)
    order = distance.argsort(-1)
    return order[..., :short_k], order[..., :long_k]


def gather_neighbours(value: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather [B,T,N,C] values with a static [B,N,K] point graph."""
    batch, frames, points, channels = value.shape
    flat = value.reshape(batch * frames, points, channels)
    expanded = index[:, None].expand(-1, frames, -1, -1).reshape(
        batch * frames, points, index.shape[-1],
    )
    offset = torch.arange(batch * frames, device=value.device)[:, None, None] * points
    global_index = (expanded + offset).reshape(-1)
    gathered = torch.index_select(flat.reshape(batch * frames * points, channels), 0, global_index)
    return gathered.reshape(
        batch, frames, points, index.shape[-1], channels,
    )


class MultiscaleGraphBlock(nn.Module):
    """Propagate local and object-scale deformation messages over the surface."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.self_projection = nn.Linear(width, width)
        self.short_projection = nn.Linear(width * 2, width)
        self.long_projection = nn.Linear(width * 2, width)
        self.output = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width),
        )

    @staticmethod
    def message(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        neighbour = gather_neighbours(x, index)
        delta = neighbour - x[..., None, :]
        # Mean signed and mean absolute messages are stable on MPS and retain
        # both direction and magnitude without the tied-gradient behaviour of
        # a hard neighbour maximum.
        return torch.cat((delta.mean(-2), delta.abs().mean(-2)), -1)

    def forward(self, x: torch.Tensor, short: torch.Tensor, long: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(x)
        update = apply_last(self.self_projection, normalized)
        update = update + apply_last(self.short_projection, self.message(normalized, short))
        update = update + apply_last(self.long_projection, self.message(normalized, long))
        result = x + apply_last(self.output, update)
        return result * valid[:, None, :, None].to(result.dtype)


class ContactRootedGraphAutoencoder(nn.Module):
    """Encode and decode deformation through a contact-seeded multiscale graph."""

    def __init__(self, latent_dim: int = 24, width: int = 64,
                 dino_width: int = 24, blocks: int = 3):
        super().__init__()
        self.latent_dim = latent_dim
        self.width = width
        self.point_dino = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, dino_width),
        )
        static_dim = 3 + dino_width + 9
        self.encoder_input = nn.Linear(3 + static_dim, width)
        self.encoder_graph = nn.ModuleList(MultiscaleGraphBlock(width) for _ in range(blocks))
        self.encoder_temporal = nn.Sequential(
            nn.Conv1d(width * 2, width, 3, padding=1), nn.SiLU(),
            nn.Conv1d(width, latent_dim, 3, padding=1),
        )
        self.decoder_input = nn.Linear(latent_dim + 6 + static_dim, width)
        self.decoder_graph = nn.ModuleList(MultiscaleGraphBlock(width) for _ in range(blocks + 1))
        self.decoder_temporal = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv1d(width, 3, 3, padding=1),
        )

    def static_features(self, reference, point_dino, contact_feature, frames):
        visual = self.point_dino(point_dino.float())
        static = torch.cat((reference.float(), visual), -1)
        static = static[:, None].expand(-1, frames, -1, -1)
        return torch.cat((static, contact_feature.float()), -1)

    @staticmethod
    def pool(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mask = valid[:, None, :, None]
        mean = (x * mask).sum(2) / mask.sum(2).clamp_min(1)
        maximum = x.masked_fill(~mask, -torch.inf).amax(2)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        return torch.cat((mean, maximum), -1)

    def encode(self, deformation, reference, point_dino, valid, contact_feature,
               short, long):
        frames = deformation.shape[1]
        x = apply_last(self.encoder_input, torch.cat((
            deformation, self.static_features(reference, point_dino, contact_feature, frames),
        ), -1))
        for block in self.encoder_graph:
            x = block(x, short, long, valid)
        return self.encoder_temporal(self.pool(x, valid).transpose(1, 2)).transpose(1, 2)

    def decode(self, latent, clean_path, reference, point_dino, valid,
               contact_feature, short, long):
        frames, points = latent.shape[1], reference.shape[1]
        dynamic = torch.cat((latent, clean_path), -1)
        dynamic = dynamic[:, :, None].expand(-1, -1, points, -1)
        x = apply_last(self.decoder_input, torch.cat((
            dynamic, self.static_features(reference, point_dino, contact_feature, frames),
        ), -1))
        for block in self.decoder_graph:
            x = block(x, short, long, valid)
        batch = x.shape[0]
        x = x.permute(0, 2, 3, 1).reshape(batch * points, self.width, frames)
        prediction = self.decoder_temporal(x).reshape(batch, points, 3, frames)
        prediction = prediction.permute(0, 3, 1, 2)
        mask = valid[:, None, :, None].to(prediction.dtype)
        prediction = prediction * mask
        centre = prediction.sum(2, keepdim=True) / mask.sum(2, keepdim=True).clamp_min(1)
        return (prediction - centre) * mask

    def forward(self, deformation, clean_path, reference, point_dino, valid,
                contact_feature, short, long):
        latent = self.encode(
            deformation, reference, point_dino, valid, contact_feature, short, long,
        )
        prediction = self.decode(
            latent, clean_path, reference, point_dino, valid, contact_feature, short, long,
        )
        return prediction, latent


class ContactGraphRefiner(nn.Module):
    """Refine a proven contact latent decoder with multiscale graph messages."""

    def __init__(self, base: nn.Module, width: int = 48,
                 dino_width: int = 16, blocks: int = 3):
        super().__init__()
        self.base = base
        self.latent_dim = base.latent_dim
        self.point_dino = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 48), nn.SiLU(), nn.Linear(48, dino_width),
        )
        # Base deformation, canonical xyz, DINO and nine contact coordinates.
        self.input = nn.Linear(3 + 3 + dino_width + 9, width)
        self.graph = nn.ModuleList(MultiscaleGraphBlock(width) for _ in range(blocks))
        self.temporal = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv1d(width, 3, 3, padding=1),
        )
        nn.init.zeros_(self.temporal[-1].weight)
        nn.init.zeros_(self.temporal[-1].bias)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def encode(self, deformation, reference, point_dino, valid, contact_feature,
               short=None, long=None):
        return self.base.encode(deformation, reference, point_dino, valid, contact_feature)

    def refine(self, base_prediction, reference, point_dino, valid,
               contact_feature, short, long):
        frames = base_prediction.shape[1]
        visual = self.point_dino(point_dino.float())
        static = torch.cat((reference.float(), visual), -1)
        static = static[:, None].expand(-1, frames, -1, -1)
        x = apply_last(self.input, torch.cat((
            base_prediction, static, contact_feature.float(),
        ), -1))
        for block in self.graph:
            x = block(x, short, long, valid)
        batch, _, points, width = x.shape
        x = x.permute(0, 2, 3, 1).reshape(batch * points, width, frames)
        residual = self.temporal(x).reshape(batch, points, 3, frames).permute(0, 3, 1, 2)
        mask = valid[:, None, :, None].to(residual.dtype)
        prediction = (base_prediction + residual) * mask
        centre = prediction.sum(2, keepdim=True) / mask.sum(2, keepdim=True).clamp_min(1)
        return (prediction - centre) * mask

    def decode(self, latent, clean_path, reference, point_dino, valid,
               contact_feature, contact_profile, contact_normal, short, long):
        base_prediction, _ = self.base.decode(
            latent, clean_path, reference, point_dino, valid,
            contact_feature, contact_profile, contact_normal,
        )
        return self.refine(
            base_prediction, reference, point_dino, valid,
            contact_feature, short, long,
        )

    def forward(self, deformation, clean_path, reference, point_dino, valid,
                contact_feature, short, long):
        latent = self.encode(
            deformation, reference, point_dino, valid, contact_feature, short, long,
        )
        # The base decoder retains its learned contact-normal component; the
        # graph only models the distributed residual response.
        feature = contact_feature
        profile = torch.exp(-0.5 * (feature[..., 4:5] / 0.45).square()) * feature[..., 8:9]
        normal = feature[..., 5:8]
        prediction = self.decode(
            latent, clean_path, reference, point_dino, valid,
            feature, profile, normal, short, long,
        )
        return prediction, latent
