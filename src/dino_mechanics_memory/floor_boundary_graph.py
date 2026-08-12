from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .model import masked_mean
from .rotation_kabsch import PointwiseKabschRotation


@dataclass
class FloorBoundaryOutput:
    point_message: Tensor
    global_message: Tensor
    edge_weight: Tensor
    signed_gap: Tensor


class FloorBoundaryGraph(nn.Module):
    """Analytic plane node with dynamic point-to-floor interaction edges."""

    contract_version = "analytic_floor_boundary_graph_v1"

    def __init__(
        self, physical_dim: int = 128, message_dim: int = 32,
        floor_dim: int = 16, cutoff_fraction: float = 0.25,
        temperature: float = 0.05,
    ):
        super().__init__()
        self.message_dim = int(message_dim)
        self.cutoff_fraction = float(cutoff_fraction)
        self.temperature = float(temperature)
        self.floor_node = nn.Parameter(torch.zeros(floor_dim))
        # physical + reference xyz + point velocity xyz + signed gap + floor node
        self.edge = nn.Sequential(
            nn.LayerNorm(physical_dim + 7 + floor_dim),
            nn.Linear(physical_dim + 7 + floor_dim, physical_dim), nn.SiLU(),
            nn.Linear(physical_dim, message_dim), nn.SiLU(),
        )

    def forward(
        self, physical_hidden: Tensor, provisional_position: Tensor,
        reference_shape: Tensor, point_mask: Tensor, radius: Tensor,
        floor_z: Tensor,
    ) -> FloorBoundaryOutput:
        frames = provisional_position.shape[1]
        normalized_position = provisional_position / radius[:, None, None, None]
        previous = torch.cat((
            normalized_position[:, :1], normalized_position[:, :-1],
        ), 1)
        velocity = normalized_position - previous
        gap = (
            provisional_position[..., 2] - floor_z[:, None, None]
        ) / radius[:, None, None]
        proximity = torch.sigmoid(
            (self.cutoff_fraction - gap) / self.temperature,
        )
        proximity = proximity * point_mask[:, None].to(proximity.dtype)
        reference = (reference_shape / radius[:, None, None])[:, None].expand(
            -1, frames, -1, -1,
        )
        floor = self.floor_node.view(1, 1, 1, -1).expand(
            physical_hidden.shape[0], frames, physical_hidden.shape[2], -1,
        )
        edge_features = torch.cat((
            physical_hidden, reference, velocity, gap[..., None], floor,
        ), -1)
        message = self.edge(edge_features) * proximity[..., None]
        expanded_mask = point_mask[:, None].expand(-1, frames, -1)
        pooled = masked_mean(message, expanded_mask, dim=2)
        return FloorBoundaryOutput(message, pooled, proximity, gap)


class BoundaryConditionedMotion(nn.Module):
    """Matched adapter with optional explicit floor-boundary messages."""

    contract_version = "boundary_conditioned_com_kabsch_v1"

    def __init__(
        self, physical_dim: int = 128, message_dim: int = 32,
        hidden_dim: int = 128, use_boundary: bool = True,
    ):
        super().__init__()
        self.use_boundary = bool(use_boundary)
        self.boundary = FloorBoundaryGraph(physical_dim, message_dim)
        self.rotation_message = nn.Linear(message_dim, physical_dim, bias=False)
        nn.init.zeros_(self.rotation_message.weight)
        self.rotation = PointwiseKabschRotation(physical_dim, hidden_dim)
        self.com_delta = nn.Sequential(
            nn.LayerNorm(physical_dim + message_dim),
            nn.Linear(physical_dim + message_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        nn.init.zeros_(self.com_delta[-1].weight)
        nn.init.zeros_(self.com_delta[-1].bias)

    def initialize_rotation(self, source: PointwiseKabschRotation) -> None:
        self.rotation.load_state_dict(source.state_dict(), strict=True)

    def forward(
        self, base_com: Tensor, physical_hidden: Tensor,
        provisional_rotation: Tensor, reference_shape: Tensor,
        observed_step: Tensor, ballistic_floor_gap: Tensor,
        point_mask: Tensor, radius: Tensor, floor_z: Tensor,
    ) -> tuple[Tensor, Tensor, FloorBoundaryOutput]:
        provisional_position = base_com[:, :, None] + torch.einsum(
            "bni,btij->btnj", reference_shape, provisional_rotation,
        )
        boundary = self.boundary(
            physical_hidden, provisional_position, reference_shape,
            point_mask, radius, floor_z,
        )
        point_message = boundary.point_message
        global_message = boundary.global_message
        if not self.use_boundary:
            point_message = torch.zeros_like(point_message)
            global_message = torch.zeros_like(global_message)
        frames = physical_hidden.shape[1]
        expanded_mask = point_mask[:, None].expand(-1, frames, -1)
        pooled_physical = masked_mean(physical_hidden, expanded_mask, dim=2)
        delta = 0.5 * radius[:, None, None] * torch.tanh(
            self.com_delta(torch.cat((pooled_physical, global_message), -1))
        )
        delta = delta.clone()
        delta[:, 0] = 0
        com = base_com + delta
        rotation, _, _ = self.rotation(
            physical_hidden + self.rotation_message(point_message),
            reference_shape, observed_step, ballistic_floor_gap,
            point_mask, radius,
        )
        return com, rotation, boundary
