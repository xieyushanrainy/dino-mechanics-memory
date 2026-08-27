from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contact_corrector import point_plane_distance


@dataclass
class SoftContactCorrectionOutput:
    position: Tensor
    correction: Tensor
    contact_activation: Tensor
    minimum_distance: Tensor
    projection: Tensor


class SoftPostDeformationContactCorrector(nn.Module):
    """Contact-local global translation after the frozen deformation reader.

    The learned gate closes a support gap only near a causal COM contact lobe.
    A deterministic multi-plane projection then guarantees non-penetration for
    the floor/axis-aligned-box boundary contract. Shape offsets are preserved.
    """

    contract_version = "soft_post_deformation_contact_corrector_mvp_v1"

    def __init__(self, physical_dim: int = 128, hidden_dim: int = 64, sigma: float = 0.08):
        super().__init__()
        self.sigma = float(sigma)
        feature_dim = physical_dim + 1 + 1 + 1 + 1 + 3 + 1
        self.gate = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -2.0)

    @staticmethod
    def _minimum_by_plane(
        position: Tensor, point_mask: Tensor, boundary_point: Tensor,
        boundary_normal: Tensor, boundary_mask: Tensor,
    ) -> Tensor:
        distance = point_plane_distance(position, boundary_point, boundary_normal)
        valid = point_mask[:, None, :, None] & boundary_mask[:, None, None, :]
        return distance.masked_fill(~valid, torch.inf).amin(2)

    @staticmethod
    def _project(
        position: Tensor, point_mask: Tensor, boundary_point: Tensor,
        boundary_normal: Tensor, boundary_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
        corrected = position
        total = position.new_zeros(position.shape[0], position.shape[1], 3)
        # Two passes resolve the orthogonal floor/box contract and are more
        # robust than a single pass if several planes are active at a corner.
        for _ in range(2):
            minimum = SoftPostDeformationContactCorrector._minimum_by_plane(
                corrected, point_mask, boundary_point, normal, boundary_mask,
            )
            depth = torch.relu(-minimum).masked_fill(~boundary_mask[:, None], 0)
            shift = torch.einsum("btm,bmi->bti", depth, normal)
            corrected = corrected + shift[:, :, None]
            total = total + shift
        return corrected, total

    def forward(
        self, proposal_position: Tensor, physical_hidden: Tensor,
        point_mask: Tensor, radius: Tensor, causal_envelope: Tensor,
        boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
        support_deadzone: float = 0.005,
    ) -> SoftContactCorrectionOutput:
        normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
        minimum_by_plane = self._minimum_by_plane(
            proposal_position, point_mask, boundary_point, normal, boundary_mask,
        )
        closest_plane = minimum_by_plane.argmin(-1)
        selected_minimum = torch.gather(
            minimum_by_plane, -1, closest_plane[..., None],
        ).squeeze(-1)
        selected_normal = torch.gather(
            normal[:, None].expand(-1, proposal_position.shape[1], -1, -1), 2,
            closest_plane[..., None, None].expand(-1, -1, 1, 3),
        ).squeeze(2)
        pooled = (physical_hidden * point_mask[:, None, :, None]).sum(2)
        pooled = pooled / point_mask.sum(1, keepdim=True)[:, None].clamp_min(1)
        normalized_minimum = selected_minimum / radius[:, None]
        envelope_velocity = torch.diff(
            causal_envelope, dim=1, prepend=causal_envelope[:, :1],
        )
        deformation = proposal_position - proposal_position.mean(2, keepdim=True)
        deformation_scale = torch.linalg.vector_norm(deformation, dim=-1).mean(2)
        deformation_scale = deformation_scale / radius[:, None]
        proximity = torch.exp(
            -0.5 * (normalized_minimum.clamp_min(0) / self.sigma).square()
        )
        time = torch.linspace(
            0, 1, proposal_position.shape[1], device=proposal_position.device,
            dtype=proposal_position.dtype,
        )[None].expand(proposal_position.shape[0], -1)
        feature = torch.cat((
            pooled, normalized_minimum[..., None].clamp(-1, 2),
            causal_envelope[..., None], envelope_velocity[..., None],
            deformation_scale[..., None], selected_normal,
            time[..., None],
        ), -1)
        activation = torch.sigmoid(self.gate(feature)).squeeze(-1)
        contact_gate = activation * causal_envelope * proximity
        gap = torch.relu(
            selected_minimum - support_deadzone * radius[:, None]
        )
        learned_shift = -contact_gate[..., None] * gap[..., None] * selected_normal
        shifted = proposal_position + learned_shift[:, :, None]
        corrected, projection = self._project(
            shifted, point_mask, boundary_point, normal, boundary_mask,
        )
        final_minimum = self._minimum_by_plane(
            corrected, point_mask, boundary_point, normal, boundary_mask,
        ).amin(-1) / radius[:, None]
        return SoftContactCorrectionOutput(
            corrected, learned_shift + projection, activation,
            final_minimum, projection,
        )


def project_soft_nonpenetration(
    position: Tensor, point_mask: Tensor, boundary_point: Tensor,
    boundary_normal: Tensor, boundary_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Deterministically project a final soft point cloud out of active planes.

    Returns corrected points, global per-frame translation, and the final
    minimum signed distance. This contains no learned parameters.
    """
    corrected, projection = SoftPostDeformationContactCorrector._project(
        position, point_mask, boundary_point, boundary_normal, boundary_mask,
    )
    minimum = SoftPostDeformationContactCorrector._minimum_by_plane(
        corrected, point_mask, boundary_point, boundary_normal, boundary_mask,
    ).amin(-1)
    return corrected, projection, minimum


@dataclass
class SoftContactCorrectionLoss:
    total: Tensor
    support_gap: Tensor
    penetration: Tensor
    airborne_change: Tensor
    temporal: Tensor
    correction_size: Tensor

    def metrics(self) -> dict[str, Tensor]:
        return {name: value for name, value in self.__dict__.items() if name != "total"}


def soft_contact_correction_loss(
    output: SoftContactCorrectionOutput, causal_envelope: Tensor,
    radius: Tensor, support_deadzone: float = 0.005,
) -> SoftContactCorrectionLoss:
    contact_weight = causal_envelope.square()
    support = torch.relu(output.minimum_distance - support_deadzone).square()
    support_gap = (support * contact_weight).sum() / contact_weight.sum().clamp_min(1e-8)
    penetration = torch.relu(-output.minimum_distance).square().mean()
    normalized = output.correction / radius[:, None, None]
    magnitude = normalized.square().sum(-1)
    airborne_weight = (1 - causal_envelope).square()
    airborne_change = (magnitude * airborne_weight).mean()
    velocity = torch.diff(normalized, dim=1)
    temporal = velocity.square().sum(-1).mean()
    correction_size = magnitude.mean()
    total = (
        10.0 * support_gap + 20.0 * penetration
        + 1.0 * airborne_change + 0.1 * temporal
        + 0.05 * correction_size
    )
    return SoftContactCorrectionLoss(
        total, support_gap, penetration, airborne_change, temporal,
        correction_size,
    )
