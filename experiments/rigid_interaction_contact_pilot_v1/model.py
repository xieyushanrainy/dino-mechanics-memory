"""Pointwise interaction encoder adapted to rigid linear contact correction."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dino_mechanics_memory.contact_corrector import (
    ContactCorrectionOutput,
    GaussianContactRigidCorrector,
    point_plane_distance,
)
from dino_mechanics_memory.model import V4InteractionEncoder


class RigidInteractionLinearCorrector(nn.Module):
    """Soft-style pointwise contact representation with rigid COM output.

    Rotation is deliberately unchanged. This is a representation-only
    comparison against the deployed V3 linear contact layer.
    """

    contract_version = "rigid_interaction_linear_contact_pilot_v1"

    def __init__(
        self, physical_dim: int = 128, interaction_dim: int = 64,
        blocks: int = 2, dropout: float = 0.1, recurrent_dim: int = 64,
    ):
        super().__init__()
        self.interaction = V4InteractionEncoder(
            interaction_dim, blocks, dropout, physical_dim=physical_dim,
        )
        self.contact_head = nn.Sequential(
            nn.LayerNorm(interaction_dim), nn.Linear(interaction_dim, 1),
        )
        # pooled interaction + minimum gap + proposal/current velocity + time
        self.input = nn.Sequential(
            nn.LayerNorm(interaction_dim + 8),
            nn.Linear(interaction_dim + 8, recurrent_dim), nn.SiLU(),
        )
        self.recurrent = nn.GRUCell(recurrent_dim, recurrent_dim)
        self.velocity_delta = nn.Linear(recurrent_dim, 3)
        self.activation = nn.Linear(recurrent_dim, 1)
        nn.init.zeros_(self.contact_head[-1].weight)
        nn.init.zeros_(self.contact_head[-1].bias)
        nn.init.zeros_(self.velocity_delta.weight)
        nn.init.zeros_(self.velocity_delta.bias)
        nn.init.zeros_(self.activation.weight)
        nn.init.constant_(self.activation.bias, -2.0)

    def forward(
        self, proposal_com: Tensor, proposal_rotation: Tensor,
        reference_shape: Tensor, physical_hidden: Tensor, point_mask: Tensor,
        radius: Tensor, observed_com: Tensor, floor_z: Tensor,
        boundary_point: Tensor, boundary_normal: Tensor,
        boundary_mask: Tensor, boundary_velocity: Tensor | None = None,
    ) -> ContactCorrectionOutput:
        del boundary_velocity
        proposal_position = proposal_com[:, :, None] + torch.einsum(
            "bni,btij->btnj", reference_shape, proposal_rotation,
        )
        latent = self.interaction(
            reference_shape, proposal_position, point_mask, floor_z,
            physical_hidden, boundary_point, boundary_normal, boundary_mask,
        )
        normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
        distance = point_plane_distance(
            proposal_position, boundary_point, normal,
        )
        valid = point_mask[:, None, :, None] & boundary_mask[:, None, None]
        normalized = distance.masked_fill(~valid, torch.inf) / radius[:, None, None, None]
        nearest = normalized.amin(-1)
        # Analytic locality prevents the learned contact head from activating
        # on distant points; the encoder learns how to distribute local mass.
        proximity = torch.sigmoid((0.15 - nearest) / 0.03)
        proximity = proximity.masked_fill(~point_mask[:, None], 0.0)
        learned = torch.sigmoid(self.contact_head(latent).squeeze(-1))
        point_weight = proximity * learned
        pooled = (latent * point_weight[..., None]).sum(2)
        pooled = pooled / point_weight.sum(2, keepdim=True).clamp_min(1e-8)
        strength = point_weight.amax(2)
        minimum = nearest.amin(2)

        batch, frames = proposal_com.shape[:2]
        hidden = proposal_com.new_zeros(batch, self.recurrent.hidden_size)
        previous_com = observed_com
        previous_velocity = proposal_com[:, 0] - observed_com
        previous_proposal = observed_com
        outputs, minima, corrections = [], [], []
        for frame in range(frames):
            proposal_velocity = proposal_com[:, frame] - previous_proposal
            feature = torch.cat((
                pooled[:, frame],
                minimum[:, frame, None].clamp(-1, 2),
                proposal_velocity / radius[:, None],
                previous_velocity / radius[:, None],
                proposal_com.new_full(
                    (batch, 1), frame / max(frames - 1, 1),
                ),
            ), -1)
            hidden = self.recurrent(self.input(feature), hidden)
            gate = strength[:, frame, None] * torch.sigmoid(
                self.activation(hidden)
            )
            delta = 0.25 * radius[:, None] * torch.tanh(
                self.velocity_delta(hidden)
            )
            raw_com = previous_com + proposal_velocity + gate * delta
            com, _, projected_minimum = GaussianContactRigidCorrector._project(
                raw_com, proposal_rotation[:, frame], reference_shape,
                point_mask, boundary_point, normal, boundary_mask,
            )
            outputs.append(com)
            minima.append(projected_minimum / radius)
            corrections.append(com - proposal_com[:, frame])
            previous_velocity = com - previous_com
            previous_com = com
            previous_proposal = proposal_com[:, frame]
        com = torch.stack(outputs, 1)
        position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", reference_shape, proposal_rotation,
        )
        return ContactCorrectionOutput(
            com=com,
            position=position,
            contact_strength=strength,
            minimum_distance=torch.stack(minima, 1),
            correction=torch.stack(corrections, 1),
        )
