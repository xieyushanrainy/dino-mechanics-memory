from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .model import masked_mean
from .rotation_kabsch import PointwiseKabschRotation


@dataclass
class ProspectiveContactOutput:
    latent: Tensor
    logits: Tensor
    event_time: Tensor


class ProspectiveContactEncoder(nn.Module):
    """Predict future floor contact without consuming learned final motion."""

    contract_version = "prospective_contact_ballistic_v1"

    def __init__(self, physical_dim: int = 128, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = int(latent_dim)
        # physical feature + reference xyz + observed step xyz + ballistic gap
        self.body = nn.Sequential(
            nn.LayerNorm(physical_dim + 7),
            nn.Linear(physical_dim + 7, physical_dim), nn.SiLU(),
            nn.Linear(physical_dim, latent_dim), nn.SiLU(),
        )
        self.contact = nn.Linear(latent_dim, 1)
        self.event = nn.Sequential(
            nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim),
            nn.SiLU(), nn.Linear(latent_dim, 1), nn.Tanh(),
        )

    def forward(
        self, physical_hidden: Tensor, reference_shape: Tensor,
        observed_step: Tensor, ballistic_floor_gap: Tensor,
        point_mask: Tensor, radius: Tensor,
    ) -> ProspectiveContactOutput:
        frames = physical_hidden.shape[1]
        descriptor = torch.cat((
            physical_hidden,
            (reference_shape / radius[:, None, None])[:, None].expand(
                -1, frames, -1, -1,
            ),
            (observed_step / radius[:, None, None])[:, None].expand(
                -1, frames, -1, -1,
            ),
            (ballistic_floor_gap / radius[:, None, None])[..., None],
        ), -1)
        latent = self.body(descriptor)
        latent = latent * point_mask[:, None, :, None]
        logits = self.contact(latent).squeeze(-1).masked_fill(
            ~point_mask[:, None], -20,
        )
        expanded = point_mask[:, None].expand(-1, frames, -1)
        pooled = masked_mean(latent, expanded, dim=2)
        return ProspectiveContactOutput(
            latent, logits, self.event(pooled).squeeze(-1),
        )


class ProspectiveConditionedMotion(nn.Module):
    """Matched control/treatment adapter on a frozen global predictor."""

    contract_version = "prospective_conditioned_motion_v1"

    def __init__(
        self, physical_dim: int = 128, contact_dim: int = 32,
        hidden_dim: int = 128, use_contact: bool = True,
    ):
        super().__init__()
        self.use_contact = bool(use_contact)
        self.contact_dim = int(contact_dim)
        self.rotation = PointwiseKabschRotation(
            physical_dim=physical_dim,
            hidden_dim=hidden_dim,
        )
        self.rotation_contact = nn.Linear(contact_dim + 1, physical_dim, bias=False)
        nn.init.zeros_(self.rotation_contact.weight)
        self.com_delta = nn.Sequential(
            nn.LayerNorm(physical_dim + contact_dim + 1),
            nn.Linear(physical_dim + contact_dim + 1, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        nn.init.zeros_(self.com_delta[-1].weight)
        nn.init.zeros_(self.com_delta[-1].bias)

    def initialize_rotation(self, source: PointwiseKabschRotation) -> None:
        """Copy the old Kabsch adapter; contact starts as a zero residual."""
        self.rotation.load_state_dict(source.state_dict(), strict=True)

    def forward(
        self, base_com: Tensor, physical_hidden: Tensor,
        contact: ProspectiveContactOutput, reference_shape: Tensor,
        observed_step: Tensor, ballistic_floor_gap: Tensor,
        point_mask: Tensor, radius: Tensor,
    ) -> tuple[Tensor, Tensor]:
        probability = torch.sigmoid(contact.logits)[..., None]
        contact_features = torch.cat((contact.latent, probability), -1)
        if not self.use_contact:
            contact_features = torch.zeros_like(contact_features)
        conditioned = torch.cat((physical_hidden, contact_features), -1)
        frames = physical_hidden.shape[1]
        expanded = point_mask[:, None].expand(-1, frames, -1)
        pooled = masked_mean(conditioned, expanded, dim=2)
        # Radius-bound the added correction and preserve the H1 anchor.
        delta = 0.5 * radius[:, None, None] * torch.tanh(self.com_delta(pooled))
        delta = delta.clone()
        delta[:, 0] = 0
        com = base_com + delta
        rotation, _, _ = self.rotation(
            physical_hidden + self.rotation_contact(contact_features),
            reference_shape, observed_step,
            ballistic_floor_gap, point_mask, radius,
        )
        return com, rotation
