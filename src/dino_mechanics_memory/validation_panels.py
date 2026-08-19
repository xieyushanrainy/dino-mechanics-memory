from __future__ import annotations

import torch
from torch import Tensor

from .contact_corrector import point_plane_distance


PANEL_NAMES = (
    "floor_only", "box_no_contact", "box_single_plane",
    "box_edge_two_plane", "box_corner_three_plane",
)


def classify_boundary_panel(
    environment: str, target: Tensor, target_mask: Tensor, radius: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
    contact_fraction: float = 0.02,
) -> str:
    """Classify one validation episode by maximum simultaneous plane contact."""
    if environment == "floor":
        return "floor_only"
    if target.shape[0] != 1:
        raise ValueError("validation panel classification expects one episode")
    distance = point_plane_distance(target, boundary_point, boundary_normal)
    valid = target_mask[..., None] & boundary_mask[:, None, None]
    plane_minimum = distance.masked_fill(~valid, torch.inf).amin(2)
    simultaneous = (plane_minimum <= contact_fraction * radius[:, None, None]).sum(-1)
    maximum = int(simultaneous.max())
    if maximum <= 0:
        return "box_no_contact"
    if maximum == 1:
        return "box_single_plane"
    if maximum == 2:
        return "box_edge_two_plane"
    return "box_corner_three_plane"
