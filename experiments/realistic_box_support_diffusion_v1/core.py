from __future__ import annotations

import torch

from experiments.diffusion_rigid_trace_v1.core import encode_increments, so3_exp
from experiments.kubric_clearance_diffusion_v1.core import CLEARANCE_SCALE, inverse_softplus
from experiments.kubric_clearance_diffusion_v1.support_core import support_chart_rotation


AXIS_TOLERANCE = 1e-4
LOGIT_EPSILON = 1e-4
BOUNDED_LOGIT_SCALE = 0.02


def axis_bounds(
    rotation: torch.Tensor,
    reference: torch.Tensor,
    boundary_point: torch.Tensor,
    boundary_normal: torch.Tensor,
    boundary_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return rotation-dependent feasible COM bounds for axis-aligned planes.

    The admissible side of every plane is ``(x - point) dot normal >= 0``.
    Bounds have shape ``[..., 3]`` and missing sides are represented by masks,
    not large sentinel coordinates.
    """
    normal = torch.nn.functional.normalize(boundary_normal, dim=-1, eps=1e-8)
    absolute = normal.abs()
    axis = absolute.argmax(-1)
    aligned = absolute.amax(-1) >= 1 - AXIS_TOLERANCE
    aligned &= (absolute.sum(-1) - absolute.amax(-1)) <= AXIS_TOLERANCE
    active = boundary_mask & aligned
    rotated = torch.einsum("bni,b...ij->b...nj", reference, rotation)
    lead_dimensions = rotation.ndim - 3

    shape = (*rotation.shape[:-2], 3)
    lower = torch.zeros(shape, dtype=rotation.dtype, device=rotation.device)
    upper = torch.zeros_like(lower)
    lower_mask = torch.zeros(shape, dtype=torch.bool, device=rotation.device)
    upper_mask = torch.zeros_like(lower_mask)
    for coordinate in range(3):
        coordinate_plane = active & (axis == coordinate)
        positive = coordinate_plane & (normal[..., coordinate] > 0)
        negative = coordinate_plane & (normal[..., coordinate] < 0)
        lower_plane = boundary_point[..., coordinate].masked_fill(~positive, -torch.inf).amax(-1)
        upper_plane = boundary_point[..., coordinate].masked_fill(~negative, torch.inf).amin(-1)
        plane_shape = (positive.shape[0],) + (1,) * lead_dimensions
        rotated_minimum = rotated[..., coordinate].amin(-1)
        rotated_maximum = rotated[..., coordinate].amax(-1)
        lower[..., coordinate] = lower_plane.reshape(plane_shape) - rotated_minimum
        upper[..., coordinate] = upper_plane.reshape(plane_shape) - rotated_maximum
        episode_shape = (positive.shape[0],) + (1,) * lead_dimensions
        lower_mask[..., coordinate] = positive.any(-1).reshape(episode_shape)
        upper_mask[..., coordinate] = negative.any(-1).reshape(episode_shape)
    return lower, upper, lower_mask, upper_mask


def encode_boundary_chart(data: dict) -> dict:
    """Encode target SE(3) in a boundary-size equivariant six-channel chart."""
    rotation_step = encode_increments(
        data["observed_rotation"], data["rotation"], data["observed_com"],
        data["com"], data["radius"], False,
    )
    previous = torch.cat((data["observed_com"][:, None], data["com"][:, :-1]), 1)
    delta = (data["com"] - previous) / data["radius"][:, None, None].clamp_min(1e-6)
    lower, upper, has_lower, has_upper = axis_bounds(
        data["rotation"], data["physics_reference"],
        data["physics_boundary_point"], data["physics_boundary_normal"],
        data["physics_boundary_mask"],
    )
    radius = data["radius"][:, None, None].clamp_min(1e-6)
    both = has_lower & has_upper
    only_lower = has_lower & ~has_upper
    only_upper = has_upper & ~has_lower
    safe_lower = torch.where(has_lower, lower, torch.zeros_like(lower))
    safe_upper = torch.where(has_upper, upper, torch.ones_like(upper))
    width = torch.where(both, safe_upper - safe_lower, torch.ones_like(lower)).clamp_min(1e-6)
    fraction = ((data["com"] - safe_lower) / width).clamp(LOGIT_EPSILON, 1 - LOGIT_EPSILON)
    bounded = torch.logit(fraction)
    observed_lower, observed_upper, observed_has_lower, observed_has_upper = axis_bounds(
        data["observed_rotation"][:, None], data["physics_reference"],
        data["physics_boundary_point"], data["physics_boundary_normal"],
        data["physics_boundary_mask"],
    )
    observed_both = observed_has_lower[:, 0] & observed_has_upper[:, 0]
    observed_safe_lower = torch.where(
        observed_has_lower[:, 0], observed_lower[:, 0], torch.zeros_like(observed_lower[:, 0]),
    )
    observed_safe_upper = torch.where(
        observed_has_upper[:, 0], observed_upper[:, 0], torch.ones_like(observed_upper[:, 0]),
    )
    observed_width = torch.where(
        observed_both, observed_safe_upper - observed_safe_lower,
        torch.ones_like(observed_safe_lower),
    ).clamp_min(1e-6)
    observed_fraction = (
        (data["observed_com"] - observed_safe_lower) / observed_width
    ).clamp(LOGIT_EPSILON, 1 - LOGIT_EPSILON)
    observed_bounded = torch.logit(observed_fraction)
    previous_bounded = torch.cat((observed_bounded[:, None], bounded[:, :-1]), 1)
    bounded_increment = bounded - previous_bounded
    lower_clearance = ((data["com"] - safe_lower) / radius).clamp_min(5e-5)
    upper_clearance = ((safe_upper - data["com"]) / radius).clamp_min(5e-5)
    lower_latent = inverse_softplus(lower_clearance / CLEARANCE_SCALE).clamp(-6, 6)
    upper_latent = inverse_softplus(upper_clearance / CLEARANCE_SCALE).clamp(-6, 6)
    coordinate = delta
    coordinate = torch.where(both, bounded_increment * BOUNDED_LOGIT_SCALE, coordinate)
    coordinate = torch.where(only_lower, lower_latent, coordinate)
    coordinate = torch.where(only_upper, upper_latent, coordinate)
    data["token"] = torch.cat((rotation_step, coordinate), -1)
    data["chart_lower"] = lower
    data["chart_upper"] = upper
    data["chart_has_lower"] = has_lower
    data["chart_has_upper"] = has_upper
    data["chart_infeasible"] = both & (upper <= lower)
    return data


def decode_boundary_chart(
    token: torch.Tensor,
    observed_com: torch.Tensor,
    observed_rotation: torch.Tensor,
    radius: torch.Tensor,
    reference: torch.Tensor,
    boundary_point: torch.Tensor,
    boundary_normal: torch.Tensor,
    boundary_mask: torch.Tensor,
    support_up: torch.Tensor | None = None,
    rest_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode free axes, one-sided walls, and bounded box axes natively."""
    com, rotation = observed_com, observed_rotation
    initial_lower, initial_upper, initial_has_lower, initial_has_upper = axis_bounds(
        rotation[:, None], reference, boundary_point, boundary_normal, boundary_mask,
    )
    initial_both = initial_has_lower[:, 0] & initial_has_upper[:, 0]
    initial_safe_lower = torch.where(
        initial_has_lower[:, 0], initial_lower[:, 0], torch.zeros_like(initial_lower[:, 0]),
    )
    initial_safe_upper = torch.where(
        initial_has_upper[:, 0], initial_upper[:, 0], torch.ones_like(initial_upper[:, 0]),
    )
    initial_width = torch.where(
        initial_both, initial_safe_upper - initial_safe_lower,
        torch.ones_like(initial_safe_lower),
    ).clamp_min(1e-6)
    initial_fraction = ((com - initial_safe_lower) / initial_width).clamp(
        LOGIT_EPSILON, 1 - LOGIT_EPSILON,
    )
    bounded_state = torch.logit(initial_fraction)
    coms, rotations, feasible = [], [], []
    for frame in range(token.shape[1]):
        rotation = rotation @ so3_exp(token[:, frame, :3])
        if support_up is not None and rest_mask is not None:
            rotation = support_chart_rotation(rotation, support_up, rest_mask[:, frame])
        lower, upper, has_lower, has_upper = axis_bounds(
            rotation[:, None], reference, boundary_point, boundary_normal, boundary_mask,
        )
        lower, upper = lower[:, 0], upper[:, 0]
        has_lower, has_upper = has_lower[:, 0], has_upper[:, 0]
        both = has_lower & has_upper
        only_lower = has_lower & ~has_upper
        only_upper = has_upper & ~has_lower
        safe_lower = torch.where(has_lower, lower, torch.zeros_like(lower))
        safe_upper = torch.where(has_upper, upper, torch.ones_like(upper))
        latent = token[:, frame, 3:]
        candidate = com + latent * radius[:, None]
        clearance = torch.nn.functional.softplus(latent) * CLEARANCE_SCALE * radius[:, None]
        candidate = torch.where(only_lower, safe_lower + clearance, candidate)
        candidate = torch.where(only_upper, safe_upper - clearance, candidate)
        width = torch.where(both, safe_upper - safe_lower, torch.ones_like(lower))
        bounded_state = bounded_state + latent / BOUNDED_LOGIT_SCALE
        bounded = safe_lower + torch.sigmoid(bounded_state) * width.clamp_min(0)
        candidate = torch.where(both, bounded, candidate)
        com = candidate
        coms.append(com)
        rotations.append(rotation)
        feasible.append((~both | (width >= 0)).all(-1))
    return torch.stack(coms, 1), torch.stack(rotations, 1), torch.stack(feasible, 1)


def plane_features(data: dict) -> torch.Tensor:
    """Observation-relative, scale-normalized plane tokens.

    Features remain meaningful when a box is translated or resized: normal,
    signed COM offset, observed surface gap, and lower/upper axis sign.
    """
    normal = torch.nn.functional.normalize(data["physics_boundary_normal"], dim=-1, eps=1e-8)
    radius = data["radius"][:, None].clamp_min(1e-6)
    offset = ((data["observed_com"][:, None] - data["physics_boundary_point"]) * normal).sum(-1)
    offset = offset / radius
    rotated = torch.einsum("bni,bij->bnj", data["physics_reference"], data["observed_rotation"])
    support = torch.einsum("bni,bpi->bnp", rotated, normal).amin(1) / radius
    gap = offset + support
    return torch.cat((normal, offset[..., None], gap[..., None]), -1)


def signed_plane_minimum(
    com: torch.Tensor,
    rotation: torch.Tensor,
    reference: torch.Tensor,
    boundary_point: torch.Tensor,
    boundary_normal: torch.Tensor,
    boundary_mask: torch.Tensor,
    radius: torch.Tensor,
) -> torch.Tensor:
    position = com[..., None, :] + torch.einsum("bni,b...ij->b...nj", reference, rotation)
    normal = torch.nn.functional.normalize(boundary_normal, dim=-1, eps=1e-8)
    plane_shape = (com.shape[0],) + (1,) * (position.ndim - 2) + boundary_point.shape[1:]
    relative = position[..., None, :] - boundary_point.reshape(plane_shape)
    distance = (relative * normal.reshape(plane_shape)).sum(-1)
    radius_shape = (radius.shape[0],) + (1,) * (distance.ndim - 1)
    distance = distance / radius.reshape(radius_shape)
    plane_minimum = distance.amin(-2)
    mask_shape = (com.shape[0],) + (1,) * (plane_minimum.ndim - 2) + (boundary_mask.shape[1],)
    mask = boundary_mask.reshape(mask_shape)
    return plane_minimum.masked_fill(~mask, torch.inf)
