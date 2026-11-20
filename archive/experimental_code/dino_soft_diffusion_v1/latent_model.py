from __future__ import annotations
# Archived standalone experiment; E15d is the supported mixed diffusion path.

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import ResidualBlock, timestep_embedding

from .model import ProtectedDinoPathDenoiser


class DeformationAutoencoder(nn.Module):
    """Compact trajectory latent with a continuous point-conditioned decoder."""

    def __init__(self, latent_dim: int = 24, width: int = 64, dino_width: int = 24):
        super().__init__()
        self.latent_dim = latent_dim
        self.width = width
        self.point_dino = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, dino_width),
        )
        self.encoder_in = nn.Conv1d(3 + 3 + dino_width, width, 3, padding=1)
        self.encoder_blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(3))
        self.encoder_context = nn.Parameter(torch.zeros(1, width))
        self.encoder_out = nn.Conv1d(width * 2, latent_dim, 3, padding=1)

        self.decoder_in = nn.Conv1d(latent_dim + 6 + 3 + dino_width, width, 3, padding=1)
        self.decoder_blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(4))
        self.decoder_context = nn.Sequential(
            nn.Linear(latent_dim, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.decoder_out = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, 3, 3, padding=1),
        )

    def encode(self, deformation, point_reference, point_dino, point_valid):
        batch, frames, points, _ = deformation.shape
        visual = self.point_dino(point_dino.float())
        static = torch.cat((point_reference.float(), visual), -1)
        static = static[:, None].expand(-1, frames, -1, -1).contiguous()
        feature = torch.cat((deformation, static), -1)
        x = feature.permute(0, 2, 3, 1).reshape(batch * points, -1, frames)
        x = self.encoder_in(x)
        context = self.encoder_context.expand(batch * points, -1).contiguous()
        for block in self.encoder_blocks:
            x = block(x, context)
        x = x.reshape(batch, points, self.width, frames)
        mask = point_valid[:, :, None, None]
        mean = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
        maximum = x.masked_fill(~mask, -torch.inf).amax(1)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        return self.encoder_out(torch.cat((mean, maximum), 1)).transpose(1, 2)

    def decode(self, latent, clean_path, point_reference, point_dino, point_valid):
        batch, frames, _ = latent.shape
        points = point_reference.shape[1]
        visual = self.point_dino(point_dino.float())
        static = torch.cat((point_reference.float(), visual), -1)
        static = static[:, None].expand(-1, frames, -1, -1).contiguous()
        dynamic = torch.cat((latent, clean_path), -1)
        dynamic = dynamic[:, :, None].expand(-1, -1, points, -1).contiguous()
        feature = torch.cat((dynamic, static), -1)
        x = feature.permute(0, 2, 3, 1).reshape(batch * points, -1, frames)
        x = self.decoder_in(x)
        context = self.decoder_context(latent.mean(1))
        context = context[:, None].expand(-1, points, -1).contiguous().reshape(batch * points, -1)
        for block in self.decoder_blocks:
            x = block(x, context)
        prediction = self.decoder_out(x).reshape(batch, points, 3, frames)
        prediction = prediction.permute(0, 3, 1, 2)
        mask = point_valid[:, None, :, None].to(prediction.dtype)
        prediction = prediction * mask
        centre = prediction.sum(2, keepdim=True) / mask.sum(2, keepdim=True).clamp_min(1)
        return (prediction - centre) * mask

    def forward(self, deformation, clean_path, point_reference, point_dino, point_valid):
        latent = self.encode(deformation, point_reference, point_dino, point_valid)
        return self.decode(latent, clean_path, point_reference, point_dino, point_valid), latent


class LatentDenoiser(nn.Module):
    """Denoise one coherent deformation token per frame."""

    def __init__(self, latent_dim: int, condition_dim: int, frames: int,
                 width: int = 128, blocks: int = 5):
        super().__init__()
        self.width = width
        self.frame = nn.Parameter(torch.randn(1, width, frames) * 0.02)
        self.input = nn.Conv1d(latent_dim + 6, width, 3, padding=1)
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, latent_dim, 3, padding=1),
        )

    def forward(self, noisy_latent, clean_path, step, condition):
        time = timestep_embedding(step, self.width).to(noisy_latent.dtype)
        context = self.condition(torch.cat((condition, time), -1))
        x = torch.cat((noisy_latent, clean_path), -1).transpose(1, 2)
        x = self.input(x) + self.frame
        for block in self.blocks:
            x = block(x, context)
        return self.output(x).transpose(1, 2)


class JointPathLatentDiffusion(nn.Module):
    """Protected E1b path plus a coherent DINO-conditioned deformation latent."""

    def __init__(self, path: ProtectedDinoPathDenoiser, latent_dim: int,
                 condition_dim: int, frames: int):
        super().__init__()
        self.path = path
        self.dino = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 128), nn.SiLU(), nn.Linear(128, 64),
        )
        self.latent = LatentDenoiser(latent_dim, condition_dim + 64, frames)
        for parameter in self.path.parameters():
            parameter.requires_grad_(False)

    def forward(self, noisy_path, noisy_latent, step, condition,
                plane_token, plane_mask, dino_global):
        with torch.no_grad():
            clean_path = self.path(
                noisy_path, step, condition, plane_token, plane_mask, dino_global,
            ).clamp(-6, 6)
        visual = self.dino(dino_global)
        clean_latent = self.latent(
            noisy_latent, clean_path, step, torch.cat((condition, visual), -1),
        )
        return clean_path, clean_latent


@torch.no_grad()
def sample_path_latent(model, abar, inputs, path_shape, latent_shape, generator,
                       prediction_type="x0"):
    path = torch.randn(path_shape, device=inputs["condition"].device, generator=generator)
    latent = torch.randn(latent_shape, device=path.device, generator=generator)
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((path_shape[0],), index, device=path.device, dtype=torch.long)
        clean_path, latent_output = model(path, latent, step, **inputs)
        clean_path = clean_path.clamp(-6, 6)
        clean_latent = (
            torch.sqrt(abar[index]) * latent
            - torch.sqrt(1 - abar[index]) * latent_output
            if prediction_type == "v" else latent_output
        )
        clean_latent = clean_latent.clamp(-6, 6)
        a = abar[index]
        path_epsilon = (path - torch.sqrt(a) * clean_path) / torch.sqrt(1 - a).clamp_min(1e-6)
        latent_epsilon = (latent - torch.sqrt(a) * clean_latent) / torch.sqrt(1 - a).clamp_min(1e-6)
        if index:
            path = torch.sqrt(abar[index - 1]) * clean_path + torch.sqrt(
                1 - abar[index - 1]
            ) * path_epsilon
            latent = torch.sqrt(abar[index - 1]) * clean_latent + torch.sqrt(
                1 - abar[index - 1]
            ) * latent_epsilon
        else:
            path, latent = clean_path, clean_latent
    return path, latent


@torch.no_grad()
def sample_sequential_latent(model, abar, inputs, path_shape, latent_shape, generator,
                             prediction_type="x0"):
    """Generate the path first, then diffuse deformation against a fixed path."""
    path = torch.randn(path_shape, device=inputs["condition"].device, generator=generator)
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((path_shape[0],), index, device=path.device, dtype=torch.long)
        clean_path = model.path(
            path, step, inputs["condition"], inputs["plane_token"],
            inputs["plane_mask"], inputs["dino_global"],
        ).clamp(-6, 6)
        a = abar[index]
        epsilon = (path - torch.sqrt(a) * clean_path) / torch.sqrt(1 - a).clamp_min(1e-6)
        if index:
            path = torch.sqrt(abar[index - 1]) * clean_path + torch.sqrt(
                1 - abar[index - 1]
            ) * epsilon
        else:
            path = clean_path

    latent = torch.randn(latent_shape, device=path.device, generator=generator)
    visual = model.dino(inputs["dino_global"])
    latent_condition = torch.cat((inputs["condition"], visual), -1)
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((latent_shape[0],), index, device=path.device, dtype=torch.long)
        latent_output = model.latent(latent, path, step, latent_condition)
        clean_latent = (
            torch.sqrt(abar[index]) * latent
            - torch.sqrt(1 - abar[index]) * latent_output
            if prediction_type == "v" else latent_output
        ).clamp(-6, 6)
        a = abar[index]
        epsilon = (latent - torch.sqrt(a) * clean_latent) / torch.sqrt(1 - a).clamp_min(1e-6)
        if index:
            latent = torch.sqrt(abar[index - 1]) * clean_latent + torch.sqrt(
                1 - abar[index - 1]
            ) * epsilon
        else:
            latent = clean_latent
    return path, latent
