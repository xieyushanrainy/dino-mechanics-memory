from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import ResidualBlock, timestep_embedding


PATCH_WRENCH_DIM = 12


def inverse_3x3(matrix: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    """MPS-safe differentiable inverse for small batched matrices."""
    a, b, c = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    d, e, f = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    g, h, i = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
    cofactor = torch.stack((
        e*i-f*h, c*h-b*i, b*f-c*e,
        f*g-d*i, a*i-c*g, c*d-a*f,
        d*h-e*g, b*g-a*h, a*e-b*d,
    ), -1).reshape(*matrix.shape[:-2], 3, 3)
    determinant = a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)
    sign = torch.where(determinant < 0, -torch.ones_like(determinant), torch.ones_like(determinant))
    determinant = sign * determinant.abs().clamp_min(epsilon)
    return cofactor / determinant[..., None, None]


class PatchWrenchDenoiser(nn.Module):
    """Joint path/contact/deformation diffusion with patch moments and wrench."""

    def __init__(self, path_prior: nn.Module, latent_dim: int, condition_dim: int,
                 dino_dim: int, frames: int, width: int = 160, blocks: int = 6):
        super().__init__()
        self.path_prior = path_prior
        self.latent_dim = latent_dim
        self.width = width
        self.dino = nn.Sequential(
            nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 128), nn.SiLU(), nn.Linear(128, 64),
        )
        self.input = nn.Conv1d(6 + 7 + latent_dim + PATCH_WRENCH_DIM + 6, width, 3, padding=1)
        self.frame = nn.Parameter(torch.randn(1, width, frames) * .02)
        self.condition = nn.Sequential(
            nn.Linear(condition_dim + 64 + width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(ResidualBlock(width, width) for _ in range(blocks))
        self.norm = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU())
        self.path_residual = nn.Conv1d(width, 6, 3, padding=1)
        self.contact = nn.Conv1d(width, 7, 3, padding=1)
        self.latent = nn.Conv1d(width, latent_dim, 3, padding=1)
        self.patch_wrench = nn.Conv1d(width, PATCH_WRENCH_DIM, 3, padding=1)
        nn.init.zeros_(self.path_residual.weight); nn.init.zeros_(self.path_residual.bias)
        nn.init.zeros_(self.patch_wrench.weight); nn.init.zeros_(self.patch_wrench.bias)
        for parameter in self.path_prior.parameters():
            parameter.requires_grad_(False)

    def load_e13(self, state: dict) -> None:
        """Preserve E13 exactly while inserting zeroed patch/wrench channels."""
        own = self.state_dict()
        for key, value in state.items():
            if key == "input.weight":
                old = value; new = own[key]
                feature = 6 + 7 + self.latent_dim
                new.zero_(); new[:, :feature] = old[:, :feature]
                new[:, feature + PATCH_WRENCH_DIM:] = old[:, feature:]
            elif key in own and own[key].shape == value.shape:
                own[key].copy_(value)
        self.load_state_dict(own)

    def forward(self, noisy_path, noisy_contact, noisy_latent, noisy_patch_wrench,
                step, condition, plane_token, plane_mask, dino_global):
        with torch.no_grad():
            prior = self.path_prior(
                noisy_path, step, condition, plane_token, plane_mask, dino_global,
            ).clamp(-6, 6)
        visual = self.dino(dino_global)
        time = timestep_embedding(step, self.width).to(noisy_path.dtype)
        context = self.condition(torch.cat((condition, visual, time), -1))
        x = torch.cat((noisy_path, noisy_contact, noisy_latent, noisy_patch_wrench, prior), -1)
        x = self.input(x.transpose(1, 2)) + self.frame
        for block in self.blocks:
            x = block(x, context)
        x = self.norm(x)
        return (
            prior + self.path_residual(x).transpose(1, 2),
            self.contact(x).transpose(1, 2),
            self.latent(x).transpose(1, 2),
            self.patch_wrench(x).transpose(1, 2),
        )


class PatchWrenchFeedbackDenoiser(PatchWrenchDenoiser):
    """A second denoising pass lets generated mechanics revise the path."""

    def __init__(self, *args, feedback_blocks: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        channels = 6 + 7 + PATCH_WRENCH_DIM + 6 + PATCH_WRENCH_DIM
        self.feedback_input = nn.Conv1d(channels, self.width, 3, padding=1)
        self.feedback_blocks = nn.ModuleList(
            ResidualBlock(self.width, self.width) for _ in range(feedback_blocks)
        )
        self.feedback_output = nn.Conv1d(self.width, self.width, 1)
        nn.init.zeros_(self.feedback_output.weight); nn.init.zeros_(self.feedback_output.bias)

    @staticmethod
    def difference(value: torch.Tensor) -> torch.Tensor:
        return torch.cat((torch.zeros_like(value[:, :1]), value[:, 1:] - value[:, :-1]), 1)

    def forward(self, noisy_path, noisy_contact, noisy_latent, noisy_patch_wrench,
                step, condition, plane_token, plane_mask, dino_global):
        with torch.no_grad():
            prior = self.path_prior(
                noisy_path, step, condition, plane_token, plane_mask, dino_global,
            ).clamp(-6, 6)
        visual = self.dino(dino_global)
        time = timestep_embedding(step, self.width).to(noisy_path.dtype)
        context = self.condition(torch.cat((condition, visual, time), -1))
        source = torch.cat((noisy_path, noisy_contact, noisy_latent, noisy_patch_wrench, prior), -1)
        x = self.input(source.transpose(1, 2)) + self.frame
        for block in self.blocks:
            x = block(x, context)
        normalized = self.norm(x)
        first_path = prior + self.path_residual(normalized).transpose(1, 2)
        first_contact = self.contact(normalized).transpose(1, 2)
        first_patch = self.patch_wrench(normalized).transpose(1, 2)
        feedback = torch.cat((
            first_path, first_contact, first_patch,
            self.difference(first_path), self.difference(first_patch),
        ), -1).transpose(1, 2)
        feedback = self.feedback_input(feedback)
        for block in self.feedback_blocks:
            feedback = block(feedback, context)
        refined = self.norm(x + self.feedback_output(feedback))
        return (
            prior + self.path_residual(refined).transpose(1, 2),
            self.contact(refined).transpose(1, 2),
            self.latent(refined).transpose(1, 2),
            self.patch_wrench(refined).transpose(1, 2),
        )


def covariance_to_state(covariance: torch.Tensor, epsilon: float = 1e-4) -> torch.Tensor:
    eye = torch.eye(3, device=covariance.device, dtype=covariance.dtype)
    chol = torch.linalg.cholesky(covariance + epsilon * eye)
    return torch.stack((
        chol[..., 0, 0].log(), chol[..., 1, 1].log(), chol[..., 2, 2].log(),
        chol[..., 1, 0], chol[..., 2, 0], chol[..., 2, 1],
    ), -1)


def state_to_covariance(state: torch.Tensor) -> torch.Tensor:
    diagonal = state[..., :3].clamp(-7, 2).exp()
    chol = torch.zeros(*state.shape[:-1], 3, 3, device=state.device, dtype=state.dtype)
    chol[..., 0, 0], chol[..., 1, 1], chol[..., 2, 2] = diagonal.unbind(-1)
    chol[..., 1, 0], chol[..., 2, 0], chol[..., 2, 1] = state[..., 3:6].unbind(-1)
    return chol @ chol.transpose(-1, -2)


def decode_patch_wrench(normalized, mean, scale, reference, point_valid):
    state = normalized * scale + mean
    covariance = state_to_covariance(state[..., :6])
    pressure_centroid = state[..., 6:9].clamp(-2, 2)
    impulse = state[..., 9:12]
    # The geometric contact centroid is supplied separately by the contact head;
    # pressure is distributed anisotropically around the generated pressure centre.
    delta = reference[:, None].float() - pressure_centroid[:, :, None]
    regularized = covariance + 2e-3 * torch.eye(3, device=state.device)
    inverse = inverse_3x3(regularized)
    mahalanobis = torch.einsum("btni,btij,btnj->btn", delta, inverse, delta)
    weight = torch.softmax((-0.5 * mahalanobis).masked_fill(~point_valid[:, None], -1e4), -1)
    return state, covariance, pressure_centroid, impulse, weight


class PointPressureDecoder(nn.Module):
    """Decode compact patch state into pressure over observed surface points."""

    def __init__(self, dino_dim: int, hidden: int = 64):
        super().__init__()
        self.visual = nn.Sequential(
            nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 16), nn.SiLU(),
        )
        self.residual = nn.Sequential(
            nn.Linear(3 + 3 + 1 + 7 + PATCH_WRENCH_DIM + 16, hidden), nn.SiLU(),
            nn.Linear(hidden, 32), nn.SiLU(), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.residual[-1].weight); nn.init.zeros_(self.residual[-1].bias)

    def forward(self, contact_state, patch_state, reference, point_dino, point_valid):
        seed_covariance = state_to_covariance(patch_state[..., :6])
        seed_centroid = patch_state[..., 6:9].clamp(-2, 2)
        impulse = patch_state[..., 9:12]
        delta = reference[:, None].float() - seed_centroid[:, :, None]
        inverse = inverse_3x3(seed_covariance + 2e-3 * torch.eye(3, device=reference.device))
        mahalanobis = torch.einsum("btni,btij,btnj->btn", delta, inverse, delta)
        frames, points = contact_state.shape[1], reference.shape[1]
        visual = self.visual(torch.nan_to_num(point_dino.float()))[:, None].expand(-1, frames, -1, -1)
        feature = torch.cat((
            reference[:, None].float().expand(-1, frames, -1, -1), delta,
            torch.sqrt(delta.square().sum(-1, keepdim=True).clamp_min(1e-8)),
            contact_state[:, :, None].expand(-1, -1, points, -1),
            patch_state[:, :, None].expand(-1, -1, points, -1), visual,
        ), -1)
        logits = (-0.5 * mahalanobis.clamp_max(1e4) + self.residual(feature).squeeze(-1))
        logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
        logits = logits.masked_fill(~point_valid[:, None], -1e4)
        weight = torch.softmax(logits, -1)
        weight = torch.nan_to_num(weight, nan=0.) * point_valid[:, None]
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
        centroid = torch.einsum("btn,bni->bti", weight, reference.float())
        centered = reference[:, None].float() - centroid[:, :, None]
        covariance = torch.einsum("btn,btni,btnj->btij", weight, centered, centered)
        return patch_state, covariance, centroid, impulse, weight, logits


class DynamicPointPressureDecoder(PointPressureDecoder):
    """Point pressure conditioned on the current clean pose-to-floor geometry."""

    def __init__(self, dino_dim: int, hidden: int = 64):
        super().__init__(dino_dim, hidden)
        self.residual = nn.Sequential(
            nn.Linear(3 + 3 + 1 + 7 + PATCH_WRENCH_DIM + 16 + 1 + 3 + 3, hidden), nn.SiLU(),
            nn.Linear(hidden, 32), nn.SiLU(), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.residual[-1].weight); nn.init.zeros_(self.residual[-1].bias)

    def forward(self, contact_state, patch_state, reference, point_dino, point_valid,
                world_relative, signed_gap, point_velocity):
        seed_covariance = state_to_covariance(patch_state[..., :6])
        seed_centroid = patch_state[..., 6:9].clamp(-2, 2)
        impulse = patch_state[..., 9:12]
        delta = reference[:, None].float() - seed_centroid[:, :, None]
        inverse = inverse_3x3(seed_covariance + 2e-3 * torch.eye(3, device=reference.device))
        mahalanobis = torch.einsum("btni,btij,btnj->btn", delta, inverse, delta)
        frames, points = contact_state.shape[1], reference.shape[1]
        visual = self.visual(torch.nan_to_num(point_dino.float()))[:, None].expand(-1, frames, -1, -1)
        feature = torch.cat((
            reference[:, None].float().expand(-1, frames, -1, -1), delta,
            torch.sqrt(delta.square().sum(-1, keepdim=True).clamp_min(1e-8)),
            contact_state[:, :, None].expand(-1, -1, points, -1),
            patch_state[:, :, None].expand(-1, -1, points, -1), visual,
            signed_gap[..., None], point_velocity, world_relative,
        ), -1)
        relative_gap = signed_gap - signed_gap.masked_fill(
            ~point_valid[:, None], torch.inf,
        ).amin(-1, keepdim=True)
        geometry_bias = -relative_gap.clamp_min(0) / .04
        logits = -0.5 * mahalanobis.clamp_max(1e4) + geometry_bias + self.residual(feature).squeeze(-1)
        logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
        logits = logits.masked_fill(~point_valid[:, None], -1e4)
        weight = torch.softmax(logits, -1)
        weight = torch.nan_to_num(weight, nan=0.) * point_valid[:, None]
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
        centroid = torch.einsum("btn,bni->bti", weight, reference.float())
        centered = reference[:, None].float() - centroid[:, :, None]
        covariance = torch.einsum("btn,btni,btnj->btij", weight, centered, centered)
        return patch_state, covariance, centroid, impulse, weight, logits


class GeometryWrenchFeedback(nn.Module):
    """Refine path and wrench from derived pressure moments in the same step."""

    def __init__(self, width: int = 96):
        super().__init__()
        # path, contact, patch state, centroid, covariance(6), impulse, torque
        channels = 6 + 7 + PATCH_WRENCH_DIM + 3 + 6 + 3 + 3
        self.network = nn.Sequential(
            nn.Conv1d(channels, width, 3, padding=1), nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv1d(width, 6 + PATCH_WRENCH_DIM, 1),
        )
        nn.init.zeros_(self.network[-1].weight); nn.init.zeros_(self.network[-1].bias)

    @staticmethod
    def covariance_vector(covariance):
        return torch.stack((
            covariance[..., 0, 0], covariance[..., 1, 1], covariance[..., 2, 2],
            covariance[..., 1, 0], covariance[..., 2, 0], covariance[..., 2, 1],
        ), -1)

    def forward(self, path, contact, patch, decoded):
        centroid, impulse = decoded[2], decoded[3]
        torque = torch.linalg.cross(centroid, impulse)
        feature = torch.cat((
            path, contact, patch, centroid,
            self.covariance_vector(decoded[1]), impulse, torque,
        ), -1)
        residual = self.network(feature.transpose(1, 2)).transpose(1, 2)
        return path + residual[..., :6], patch + residual[..., 6:]
