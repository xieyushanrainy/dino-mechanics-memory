from __future__ import annotations

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import ResidualBlock


def oracle_floor_contact_features(batch, patch_temperature: float = 0.08):
    """Build a soft contact coordinate system from recorded geometry only.

    The construction deliberately does not inspect the deformation target.  It
    uses the target pose and the dataset's frame-level contact label to locate
    the part of the canonical reference surface that is closest to the floor.
    """
    reference = batch["point_reference"].float()
    radius = batch["radius"].float()
    com = batch["com"].float()
    rotation = batch["rotation"].float()
    point_valid = batch["point_valid"][:, None] & batch["target_point_valid"]
    canonical = reference[:, None] * radius[:, None, None, None]
    rigid_position = com[:, :, None] + torch.einsum(
        "btni,btij->btnj", canonical, rotation,
    )
    floor = batch["physics_boundary_point"][:, :1, 2].float()
    gap = (rigid_position[..., 2] - floor[:, None]) / radius[:, None, None].clamp_min(1e-6)
    minimum = gap.masked_fill(~point_valid, torch.inf).amin(-1, keepdim=True)
    relative_gap = (gap - minimum).clamp_min(0)
    weight = torch.exp(-0.5 * (relative_gap / patch_temperature).square()) * point_valid
    active = batch["physics_contact"] & batch["valid"]
    weight = weight * active[..., None]
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)

    anchor = torch.einsum("btn,bni->bti", weight, reference)
    delta = reference[:, None] - anchor[:, :, None]
    distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    profile = torch.exp(-0.5 * (distance / 0.45).square()) * active[..., None, None]
    world_normal = rotation.new_zeros(*rotation.shape[:2], 3)
    world_normal[..., 2] = 1
    local_normal = torch.einsum("bti,btji->btj", world_normal, rotation)
    normal = local_normal[:, :, None].expand(-1, -1, reference.shape[1], -1)
    feature = torch.cat((
        weight[..., None] * reference.shape[1], delta, distance, normal,
        active[..., None, None].expand(-1, -1, reference.shape[1], -1).float(),
    ), -1)
    return feature, profile, normal, weight, gap


def contact_features_from_prediction(reference, rotation, weight, active):
    """Convert predicted contact probabilities into decoder features."""
    anchor = torch.einsum("btn,bni->bti", weight, reference.float())
    delta = reference[:, None].float() - anchor[:, :, None]
    distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    profile = torch.exp(-0.5 * (distance / 0.45).square()) * active[..., None, None]
    world_normal = rotation.new_zeros(*rotation.shape[:2], 3)
    world_normal[..., 2] = 1
    local_normal = torch.einsum("bti,btji->btj", world_normal, rotation.float())
    normal = local_normal[:, :, None].expand(-1, -1, reference.shape[1], -1)
    feature = torch.cat((
        weight[..., None] * reference.shape[1], delta, distance, normal,
        active[..., None, None].expand(-1, -1, reference.shape[1], -1),
    ), -1)
    return feature, profile, normal


class ContactPatchPredictor(nn.Module):
    """Predict contact timing and a soft surface patch from deployable inputs."""

    def __init__(self, dino_width: int = 16, global_width: int = 32, hidden: int = 96):
        super().__init__()
        self.point_dino = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 48), nn.SiLU(), nn.Linear(48, dino_width),
        )
        self.global_dino = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 64), nn.SiLU(), nn.Linear(64, global_width),
        )
        point_dim = 3 + dino_width + 2 + 3 + 6 + global_width + 1
        self.point_head = nn.Sequential(
            nn.Linear(point_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
            nn.SiLU(), nn.Linear(hidden, 1),
        )
        self.active_head = nn.Sequential(
            nn.Linear(6 + global_width + 3, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1),
        )

    def forward(self, clean_path, reference, point_dino, point_valid, dino_global,
                com, rotation, radius, boundary_point, target_valid):
        batch, frames, _ = clean_path.shape; points = reference.shape[1]
        canonical = reference[:, None].float() * radius[:, None, None, None]
        rigid = com[:, :, None].float() + torch.einsum(
            "btni,btij->btnj", canonical, rotation.float(),
        )
        floor = boundary_point[:, :1, 2].float()
        gap = (rigid[..., 2] - floor[:, None]) / radius[:, None, None].clamp_min(1e-6)
        mask = point_valid[:, None] & target_valid
        minimum = gap.masked_fill(~mask, torch.inf).amin(-1, keepdim=True)
        relative = (gap - minimum).clamp_min(0)
        world_normal = rotation.new_zeros(*rotation.shape[:2], 3); world_normal[..., 2] = 1
        local_normal = torch.einsum("bti,btji->btj", world_normal, rotation.float())
        visual = self.point_dino(point_dino.float())[:, None].expand(-1, frames, -1, -1)
        global_visual = self.global_dino(dino_global.float())[:, None, None].expand(-1, frames, points, -1)
        path = clean_path[:, :, None].expand(-1, -1, points, -1)
        ref = reference[:, None].float().expand(-1, frames, -1, -1)
        normal = local_normal[:, :, None].expand(-1, -1, points, -1)
        time = torch.linspace(0, 1, frames, device=clean_path.device, dtype=clean_path.dtype)
        time = time[None, :, None, None].expand(batch, -1, points, -1)
        logits = self.point_head(torch.cat((
            ref, visual, gap[..., None], relative[..., None], normal, path,
            global_visual, time,
        ), -1)).squeeze(-1).masked_fill(~mask, -1e4)
        weight = torch.softmax(logits, -1)
        approach = torch.diff(minimum.squeeze(-1), dim=1, prepend=minimum[:, :1, 0])
        active_input = torch.cat((
            clean_path, self.global_dino(dino_global.float())[:, None].expand(-1, frames, -1),
            minimum, approach[..., None],
            time[:, :, 0],
        ), -1)
        active_logit = self.active_head(active_input).squeeze(-1)
        active = torch.sigmoid(active_logit) * target_valid.any(-1)
        return weight, active, active_logit, gap


class ContactLatentDenoiser(nn.Module):
    """Denoise compact deformation while seeing contact in every frame."""

    def __init__(self, latent_dim: int, condition_dim: int, frames: int,
                 width: int = 128, blocks: int = 5):
        super().__init__()
        from experiments.diffusion_rigid_trace_v1.core import timestep_embedding
        self._timestep_embedding = timestep_embedding
        self.width = width
        self.frame = nn.Parameter(torch.randn(1, width, frames) * 0.02)
        # latent + clean path + active/anchor/local normal
        self.input = nn.Conv1d(latent_dim + 6 + 7, width, 3, padding=1)
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, latent_dim, 3, padding=1),
        )

    def forward(self, noisy_latent, clean_path, contact_sequence, step, condition):
        time = self._timestep_embedding(step, self.width).to(noisy_latent.dtype)
        context = self.condition(torch.cat((condition, time), -1))
        x = torch.cat((noisy_latent, clean_path, contact_sequence), -1).transpose(1, 2)
        x = self.input(x) + self.frame
        for block in self.blocks:
            x = block(x, context)
        return self.output(x).transpose(1, 2)


class ContactDeformationAutoencoder(nn.Module):
    """Compact trajectory latent decoded in a contact-centred coordinate frame."""

    def __init__(self, latent_dim: int = 24, width: int = 64, dino_width: int = 24):
        super().__init__()
        self.latent_dim = latent_dim
        self.width = width
        self.point_dino = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, dino_width),
        )
        # deformation, reference, DINO, contact weight/delta/distance/normal/active
        self.encoder_in = nn.Conv1d(3 + 3 + dino_width + 9, width, 3, padding=1)
        self.encoder_blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(3))
        self.encoder_context = nn.Parameter(torch.zeros(1, width))
        self.encoder_out = nn.Conv1d(width * 2, latent_dim, 3, padding=1)

        self.decoder_in = nn.Conv1d(latent_dim + 6 + 3 + dino_width + 9, width, 3, padding=1)
        self.decoder_blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(4))
        self.decoder_context = nn.Sequential(
            nn.Linear(latent_dim, width), nn.SiLU(), nn.Linear(width, width),
        )
        # Three unconstrained residual channels plus contact-normal compression.
        self.decoder_out = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, 4, 3, padding=1),
        )

    def _static(self, point_reference, point_dino, frames):
        visual = self.point_dino(point_dino.float())
        static = torch.cat((point_reference.float(), visual), -1)
        return static[:, None].expand(-1, frames, -1, -1).contiguous()

    def encode(self, deformation, point_reference, point_dino, point_valid, contact_feature):
        batch, frames, points, _ = deformation.shape
        feature = torch.cat((deformation, self._static(point_reference, point_dino, frames),
                             contact_feature), -1)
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

    def decode(self, latent, clean_path, point_reference, point_dino, point_valid,
               contact_feature, contact_profile, contact_normal):
        batch, frames, _ = latent.shape
        points = point_reference.shape[1]
        dynamic = torch.cat((latent, clean_path), -1)
        dynamic = dynamic[:, :, None].expand(-1, -1, points, -1).contiguous()
        feature = torch.cat((dynamic, self._static(point_reference, point_dino, frames),
                             contact_feature), -1)
        x = feature.permute(0, 2, 3, 1).reshape(batch * points, -1, frames)
        x = self.decoder_in(x)
        context = self.decoder_context(latent.mean(1))
        context = context[:, None].expand(-1, points, -1).contiguous().reshape(batch * points, -1)
        for block in self.decoder_blocks:
            x = block(x, context)
        output = self.decoder_out(x).reshape(batch, points, 4, frames).permute(0, 3, 1, 2)
        residual, compression = output[..., :3], output[..., 3:]
        prediction = residual + compression * contact_profile * contact_normal
        mask = point_valid[:, None, :, None].to(prediction.dtype)
        prediction = prediction * mask
        centre = prediction.sum(2, keepdim=True) / mask.sum(2, keepdim=True).clamp_min(1)
        return (prediction - centre) * mask, compression

    def forward(self, deformation, clean_path, point_reference, point_dino, point_valid,
                contact_feature, contact_profile, contact_normal):
        latent = self.encode(
            deformation, point_reference, point_dino, point_valid, contact_feature,
        )
        prediction, compression = self.decode(
            latent, clean_path, point_reference, point_dino, point_valid,
            contact_feature, contact_profile, contact_normal,
        )
        return prediction, latent, compression
