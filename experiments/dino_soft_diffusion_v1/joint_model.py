from __future__ import annotations

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import ResidualBlock, timestep_embedding
from experiments.realistic_box_support_diffusion_v1.core import decode_boundary_chart

from .model import ProtectedDinoPathDenoiser


class PointDeformationDenoiser(nn.Module):
    """Shared pointwise temporal denoiser with geometry/DINO conditioning."""

    def __init__(self, condition_dim: int, dino_width: int = 32,
                 width: int = 96, blocks: int = 4, geometry_dim: int = 0):
        super().__init__()
        self.width = width
        self.point_dino = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, dino_width),
        )
        # noisy deformation, noisy path, canonical xyz, point DINO
        self.input = nn.Conv1d(
            3 + 6 + 3 + dino_width + geometry_dim, width, 3, padding=1,
        )
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.output = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, 3, 3, padding=1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, noisy, noisy_path, step, condition, point_reference,
                point_dino, point_valid, geometry=None):
        batch, frames, points, _ = noisy.shape
        visual = self.point_dino(point_dino.float())
        static = torch.cat((point_reference.float(), visual), -1)
        static = static[:, None].expand(-1, frames, -1, -1)
        path = noisy_path[:, :, None].expand(-1, -1, points, -1)
        parts = (noisy, path, static) if geometry is None else (noisy, path, static, geometry)
        features = torch.cat(parts, -1)
        x = features.permute(0, 2, 3, 1).reshape(batch * points, -1, frames)
        x = self.input(x)
        time = timestep_embedding(step, self.width).to(condition.dtype)
        context = self.condition(torch.cat((condition, time), -1))
        context = context[:, None].expand(-1, points, -1).reshape(batch * points, -1)
        for block in self.blocks:
            x = block(x, context)
        hidden = x.reshape(batch, points, self.width, frames)
        predicted = self.output(x).reshape(batch, points, 3, frames).permute(0, 3, 1, 2)
        mask = point_valid[:, None, :, None].to(predicted.dtype)
        predicted = predicted * mask
        mean = predicted.sum(2, keepdim=True) / mask.sum(2, keepdim=True).clamp_min(1)
        predicted = (predicted - mean) * mask
        pooled = (hidden * point_valid[:, :, None, None]).sum(1)
        pooled = pooled / point_valid.sum(1)[:, None, None].clamp_min(1)
        return predicted, pooled.transpose(1, 2)


class JointPathDeformationDiffusion(nn.Module):
    """One reverse process for material-dependent path and deformation."""

    def __init__(self, path: ProtectedDinoPathDenoiser, condition_dim: int,
                 clean_path_condition: bool = False,
                 geometry_condition: bool = False,
                 token_mean: torch.Tensor | None = None,
                 token_scale: torch.Tensor | None = None):
        super().__init__()
        self.path = path
        self.clean_path_condition = bool(clean_path_condition)
        self.geometry_condition = bool(geometry_condition)
        # A separate projection prevents the new point-field objective from
        # destabilizing E1b's already learned path conditioner.
        self.deformation_dino = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 128), nn.SiLU(), nn.Linear(128, 64),
        )
        self.deformation = PointDeformationDenoiser(
            condition_dim + 64, geometry_dim=4 if self.geometry_condition else 0,
        )
        self.path_feedback = nn.Conv1d(self.deformation.width, 6, 1)
        nn.init.zeros_(self.path_feedback.weight)
        nn.init.zeros_(self.path_feedback.bias)
        if self.geometry_condition:
            if token_mean is None or token_scale is None:
                raise ValueError("geometry-conditioned diffusion requires path token statistics")
            self.register_buffer("path_token_mean", token_mean.detach().clone())
            self.register_buffer("path_token_scale", token_scale.detach().clone())

    def _geometry(self, clean_path, observed_com, observed_rotation, radius,
                  physics_reference, boundary_point, boundary_normal,
                  boundary_mask, point_reference):
        token = clean_path * self.path_token_scale + self.path_token_mean
        com, rotation, _ = decode_boundary_chart(
            token, observed_com, observed_rotation, radius, physics_reference,
            boundary_point, boundary_normal, boundary_mask,
        )
        canonical = point_reference * radius[:, None, None]
        position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", canonical, rotation,
        )
        observed = observed_com[:, None] + torch.einsum(
            "bni,bij->bnj", canonical, observed_rotation,
        )
        previous = torch.cat((observed[:, None], position[:, :-1]), 1)
        floor_z = boundary_point[:, :1, 2]
        gap = (position[..., 2] - floor_z[:, None]) / radius[:, None, None].clamp_min(1e-6)
        normal_step = (position[..., 2] - previous[..., 2]) / radius[:, None, None].clamp_min(1e-6)
        proximity = torch.sigmoid((0.02 - gap) / 0.01)
        time = torch.linspace(0, 1, position.shape[1], device=position.device,
                              dtype=position.dtype)[None, :, None].expand_as(gap)
        return torch.stack((gap, normal_step, proximity, time), -1)

    def forward(self, noisy_path, noisy_deformation, step, condition,
                plane_token, plane_mask, dino_global, point_reference,
                point_dino, point_valid, observed_com=None,
                observed_rotation=None, radius=None, physics_reference=None,
                boundary_point=None, boundary_normal=None, boundary_mask=None):
        path = self.path(
            noisy_path, step, condition, plane_token, plane_mask, dino_global,
        )
        global_dino = self.deformation_dino(dino_global)
        geometry = None
        if self.geometry_condition:
            geometry = self._geometry(
                path, observed_com, observed_rotation, radius, physics_reference,
                boundary_point, boundary_normal, boundary_mask, point_reference,
            )
        deformation, pooled = self.deformation(
            noisy_deformation,
            path if self.clean_path_condition else noisy_path,
            step,
            torch.cat((condition, global_dino), -1), point_reference,
            point_dino, point_valid, geometry,
        )
        feedback = self.path_feedback(pooled.transpose(1, 2)).transpose(1, 2)
        return path + feedback, deformation


@torch.no_grad()
def sample_joint(model, abar, inputs: dict, path_shape, deformation_shape, generator):
    path = torch.randn(path_shape, device=inputs["condition"].device, generator=generator)
    deformation = torch.randn(
        deformation_shape, device=inputs["condition"].device, generator=generator,
    )
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((path_shape[0],), index, device=path.device, dtype=torch.long)
        clean_path, clean_deformation = model(
            path, deformation, step, **inputs,
        )
        clean_path = clean_path.clamp(-6, 6)
        clean_deformation = clean_deformation.clamp(-6, 6)
        a = abar[index]
        path_epsilon = (path - torch.sqrt(a) * clean_path) / torch.sqrt(1 - a).clamp_min(1e-6)
        deformation_epsilon = (
            deformation - torch.sqrt(a) * clean_deformation
        ) / torch.sqrt(1 - a).clamp_min(1e-6)
        if index:
            path = torch.sqrt(abar[index - 1]) * clean_path + torch.sqrt(
                1 - abar[index - 1]
            ) * path_epsilon
            deformation = torch.sqrt(abar[index - 1]) * clean_deformation + torch.sqrt(
                1 - abar[index - 1]
            ) * deformation_epsilon
        else:
            path, deformation = clean_path, clean_deformation
    return path, deformation
