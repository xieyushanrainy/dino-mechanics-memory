"""Static-stability objective for resting poses.

`ROTATION_FAILURE_DIAGNOSIS_V1.md` section 4.4 / test-plan P1.6: no loss anywhere
in the repository asks whether a resting orientation is statically supportable.
`unified_contact_loss` already covers *touching* (`support_gap`) and *not
intersecting* (`penetration`), so a body can rest on a single corner with zero
COM velocity, no penetration and a low loss -- which is the reported
"balances at an implausible angle" symptom, and it currently costs the model
nothing.

The physical condition is that the vertical through the centre of mass passes
through the convex hull of the contact points. A differentiable hull is awkward,
so this uses a smooth surrogate: the in-plane distance from the COM projection
to the contact-weighted centroid, divided by the contact-weighted spread. Values
above 1 mean the COM projects outside the contact footprint. It is a surrogate,
not the exact support polygon -- it is monotone in the same quantity and is
enough to penalise the symptom.

Applied only to frames the *ground truth* has at rest, per section 4.4's caution
against applying static stability to frames that are still moving.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from dino_mechanics_memory.contact_corrector import point_plane_distance


@dataclass
class StabilityTerms:
    loss: Tensor            # mean relu(margin - 1)^2 over resting frames
    margin: Tensor          # mean margin ratio over resting frames
    unstable_fraction: Tensor  # fraction of supported resting frames with margin > 1
    resting_frames: Tensor
    floating_rest_fraction: Tensor  # resting frames with no predicted contact


def support_margin(
    position: Tensor, com: Tensor, point_mask: Tensor, radius: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
    contact_sigma: float = 0.05,
    minimum_footprint: float = 0.02,
    minimum_contact_weight: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """In-plane |COM - contact centroid| / contact spread, and its validity.

    Returns (margin, valid). `valid` is False where the PREDICTED pose has
    essentially no point near the dominant plane -- there the contact weights
    collapse, the footprint is undefined and the ratio would explode. Those
    frames are floating, which `false_floating_rate` already measures; folding
    them into a margin average would produce a meaningless number.
    """
    normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
    distance = point_plane_distance(position, boundary_point, normal)
    valid = point_mask[:, None, :, None] & boundary_mask[:, None, None, :]
    masked = distance.masked_fill(~valid, torch.inf)

    # Dominant plane per frame: the one the body is closest to overall.
    per_plane = masked.amin(2)                                  # [B,T,M]
    plane = per_plane.argmin(-1)                                # [B,T]
    selected_normal = torch.gather(
        normal[:, None].expand(-1, position.shape[1], -1, -1), 2,
        plane[..., None, None].expand(-1, -1, 1, 3),
    ).squeeze(2)                                                # [B,T,3]
    selected_distance = torch.gather(masked, 3, plane[..., None, None].expand(
        -1, -1, position.shape[2], 1,
    )).squeeze(3)                                               # [B,T,N]

    # Soft contact membership: points near the dominant plane.
    scale = (contact_sigma * radius)[:, None, None].clamp_min(1e-8)
    weight = torch.exp(-0.5 * (selected_distance.clamp_min(0.0) / scale).square())
    weight = torch.where(
        selected_distance < 0, torch.ones_like(weight), weight,
    ) * point_mask[:, None, :].to(weight.dtype)
    contact_weight = weight.sum(-1)
    total = contact_weight[..., None].clamp_min(1e-6)

    # Project points and COM onto the plane, then work in-plane.
    def flatten(vectors: Tensor) -> Tensor:
        along = (vectors * selected_normal[..., None, :]).sum(-1, keepdim=True)
        return vectors - along * selected_normal[..., None, :]

    flat_points = flatten(position)
    flat_com = flatten(com[..., None, :]).squeeze(-2)
    centroid = (weight[..., None] * flat_points).sum(2) / total
    spread = torch.sqrt(
        (weight * (flat_points - centroid[:, :, None]).square().sum(-1)).sum(-1)
        / total.squeeze(-1) + 1e-12
    )
    offset = torch.linalg.vector_norm(flat_com - centroid, dim=-1)
    # Floor the footprint at a physical scale rather than an epsilon, so a
    # near-degenerate contact patch cannot manufacture an unbounded ratio.
    floor = (minimum_footprint * radius)[:, None]
    margin = offset / spread.clamp_min(floor)
    return margin, contact_weight > minimum_contact_weight


def stability_loss(
    position: Tensor, com: Tensor, point_mask: Tensor, radius: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
    resting: Tensor, contact_sigma: float = 0.05,
    temperature: float = 0.1,
) -> StabilityTerms:
    margin, has_contact = support_margin(
        position, com, point_mask, radius,
        boundary_point, boundary_normal, boundary_mask, contact_sigma,
    )
    weight = (resting & has_contact).to(margin.dtype)
    divisor = weight.sum().clamp_min(1)
    # A SOFT INDICATOR, not a squared hinge.
    #
    # E7 used mean(relu(margin - 1)^2). Two failures followed from that single
    # choice. It is unbounded, so a few badly unstable frames produced a loss of
    # ~7 while the rest of the objective was ~2.6 -- the term became 85% of the
    # gradient at weight 2.0. And it optimises a MEAN while the metric being
    # gated on counts a THRESHOLD, so it pulled the worst frames down while
    # letting near-boundary frames drift across: the loss fell 7.72 -> 7.34 while
    # unstable_rest_fraction ROSE 0.467 -> 0.479.
    #
    # sigmoid((margin - 1) / tau) is a smooth count of unstable frames. It is
    # bounded in [0, 1], so the term cannot dominate; its gradient is largest
    # exactly at the margin == 1 boundary, where frames actually cross; and it
    # is a differentiable surrogate for the quantity reported.
    penalty = torch.sigmoid((margin - 1.0) / temperature)
    return StabilityTerms(
        loss=(penalty * weight).sum() / divisor,
        margin=((margin * weight).sum() / divisor).detach(),
        unstable_fraction=(
            ((margin > 1.0).to(margin.dtype) * weight).sum() / divisor
        ).detach(),
        resting_frames=weight.sum().detach(),
        floating_rest_fraction=(
            ((~has_contact) & resting).sum() / resting.sum().clamp_min(1)
        ).detach(),
    )


def resting_frames(
    target_position: Tensor, target_mask: Tensor, radius: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
    contact_fraction: float = 0.02, rest_speed_fraction: float = 0.01,
) -> Tensor:
    """Frames the GROUND TRUTH has in contact and essentially stationary."""
    distance = point_plane_distance(
        target_position, boundary_point,
        F.normalize(boundary_normal, dim=-1, eps=1e-8),
    )
    valid = target_mask[..., None] & boundary_mask[:, None, None, :]
    minimum = distance.masked_fill(~valid, torch.inf).amin((2, 3))
    contact = minimum <= contact_fraction * radius[:, None]
    target_com = (target_position * target_mask[..., None]).sum(2)
    target_com = target_com / target_mask.sum(2, keepdim=True).clamp_min(1)
    speed = torch.linalg.vector_norm(
        target_com[:, 1:] - target_com[:, :-1], dim=-1,
    ) / radius[:, None]
    slow = torch.cat((torch.zeros_like(speed[:, :1], dtype=torch.bool),
                      speed <= rest_speed_fraction), 1)
    return contact & slow & target_mask.any(2)
