from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


BOUNDARY_KEYS = (
    "boundary_point", "boundary_normal", "boundary_velocity", "boundary_mask",
)


def floor_as_boundary(floor_z: Tensor) -> dict[str, Tensor]:
    """Backward-compatible one-plane representation of the legacy floor."""
    batch = floor_z.shape[0]
    point = floor_z.new_zeros(batch, 1, 3)
    point[..., 2] = floor_z[:, None]
    normal = floor_z.new_zeros(batch, 1, 3)
    normal[..., 2] = 1
    return {
        "boundary_point": point,
        "boundary_normal": normal,
        "boundary_velocity": floor_z.new_zeros(batch, 1, 3),
        "boundary_mask": torch.ones(
            batch, 1, dtype=torch.bool, device=floor_z.device,
        ),
    }


def minimum_signed_boundary_distance(
    position: Tensor, boundary_point: Tensor, boundary_normal: Tensor,
    boundary_mask: Tensor,
) -> Tensor:
    """Minimum inward signed distance for positions shaped [B,...,N,3]."""
    normal = torch.nn.functional.normalize(boundary_normal, dim=-1, eps=1e-8)
    boundary_shape = (
        boundary_point.shape[0], *([1] * (position.ndim - 2)),
        boundary_point.shape[1], 3,
    )
    relative = position[..., None, :] - boundary_point.view(boundary_shape)
    expanded_normal = normal.view(boundary_shape)
    distance = (relative * expanded_normal).sum(-1)
    mask_shape = (
        boundary_mask.shape[0], *([1] * (position.ndim - 2)),
        boundary_mask.shape[1],
    )
    return distance.masked_fill(~boundary_mask.view(mask_shape), torch.inf).amin(-1)


@dataclass
class BoundaryGraphOutput:
    point_message: Tensor
    global_message: Tensor
    signed_distance: Tensor
    selected_weight: Tensor


class GenericBoundaryGraph(nn.Module):
    """Permutation-invariant dynamic graph from points to plane boundaries."""

    contract_version = "generic_plane_boundary_graph_v1"

    def __init__(
        self, physical_dim=128, message_dim=32, top_k=2,
        cutoff_fraction=0.25, temperature=0.05,
    ):
        super().__init__()
        self.message_dim = int(message_dim)
        self.top_k = int(top_k)
        self.cutoff_fraction = float(cutoff_fraction)
        self.temperature = float(temperature)
        # hidden + normal(3) + signed distance + normal velocity + tangent(3)
        self.edge = nn.Sequential(
            nn.LayerNorm(physical_dim + 8),
            nn.Linear(physical_dim + 8, physical_dim), nn.SiLU(),
            nn.Linear(physical_dim, message_dim), nn.SiLU(),
        )

    def forward(
        self, physical_hidden: Tensor, position: Tensor, point_mask: Tensor,
        radius: Tensor, boundary_point: Tensor, boundary_normal: Tensor,
        boundary_velocity: Tensor, boundary_mask: Tensor,
    ) -> BoundaryGraphOutput:
        if not all(value.ndim == expected for value, expected in (
            (boundary_point, 3), (boundary_normal, 3),
            (boundary_velocity, 3), (boundary_mask, 2),
        )):
            raise ValueError("boundary tensors must have [B,M,3]/[B,M] shape")
        normal = torch.nn.functional.normalize(boundary_normal, dim=-1, eps=1e-8)
        relative = position[:, :, :, None] - boundary_point[:, None, None]
        signed = torch.einsum("btnmi,bmi->btnm", relative, normal)
        previous = torch.cat((position[:, :1], position[:, :-1]), 1)
        point_velocity = position - previous
        relative_velocity = (
            point_velocity[:, :, :, None] - boundary_velocity[:, None, None]
        ) / radius[:, None, None, None, None]
        normal_velocity = torch.einsum(
            "btnmi,bmi->btnm", relative_velocity, normal,
        )
        tangent = relative_velocity - normal_velocity[..., None] * normal[:, None, None]
        normalized_signed = signed / radius[:, None, None, None]
        valid = boundary_mask[:, None, None].expand_as(normalized_signed)
        valid = valid & point_mask[:, None, :, None]
        distance_for_topk = normalized_signed.abs().masked_fill(~valid, torch.inf)
        k = min(self.top_k, boundary_point.shape[1])
        _, indices = torch.topk(distance_for_topk, k, dim=-1, largest=False)
        selected_valid = torch.gather(valid, -1, indices)
        def select(value):
            index = indices[..., None].expand(*indices.shape, value.shape[-1])
            return torch.gather(value, 3, index)
        selected_normal = select(normal[:, None, None].expand_as(relative))
        selected_tangent = select(tangent)
        selected_distance = torch.gather(normalized_signed, -1, indices)
        selected_velocity = torch.gather(normal_velocity, -1, indices)
        selected_hidden = physical_hidden[:, :, :, None].expand(-1, -1, -1, k, -1)
        features = torch.cat((
            selected_hidden, selected_normal,
            selected_distance[..., None], selected_velocity[..., None],
            selected_tangent,
        ), -1)
        weight = torch.sigmoid(
            (self.cutoff_fraction - selected_distance) / self.temperature,
        ) * selected_valid
        messages = self.edge(features) * weight[..., None]
        point_message = messages.sum(3) / selected_valid.sum(3, keepdim=True).clamp_min(1)
        point_message = point_message * point_mask[:, None, :, None]
        point_weight = point_mask[:, None, :, None].to(point_message.dtype)
        global_message = (
            (point_message * point_weight).sum(2)
            / point_weight.sum(2).clamp_min(1)
        )
        return BoundaryGraphOutput(
            point_message, global_message, normalized_signed, weight,
        )
