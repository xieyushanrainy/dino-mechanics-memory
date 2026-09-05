"""Deterministic stable-pose projection: the rotational counterpart to the
existing non-penetration safeguard.

WHY THIS IS DETERMINISTIC RATHER THAN LEARNED
E7 and a six-arm sweep (`runs/angular_sweep_v1`) trained the expert's angular
path against a stability objective across a 5x learning-rate range, a 3x weight
range, two temperatures and a no-stability control. Every arm learned a
correction of **0.8-1.8 degrees** with ~58 degrees available and a ~48 degree
pose error, converging within 1-6 epochs and then not moving. The target metric
improved by at most 0.3 percentage points.

The reason is an optimisation barrier, not tuning: escaping a balanced pose
needs a LARGE rotation through intermediate poses that score worse on a local
stability margin, and gradient descent will not take that step. This is the same
reason PPR, REST3D and SporeAgent apply stability as refinement rather than as a
learned correction.

Static stability is a feasibility constraint on the output -- a body physically
cannot rest unsupported -- not a quantity to estimate. It belongs in the same
category as non-penetration, which this pipeline already enforces deterministically
and which delivers 0.000 penetrating frames on the sealed test.

WHAT IT DOES
At frames predicted to be at rest, if the centre of mass projects outside the
contact footprint, tip the body about its contact edge until it is supported,
then re-seat it on the plane. One correction per episode, ramped in over a few
frames so the trajectory does not jump, and applied only from the first resting
frame onward so airborne motion is untouched.

Nothing here is fitted. The only constants are a rest threshold, a contact band
and the tip search range, all stated below.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from dino_mechanics_memory.contact_corrector import (
    GaussianContactRigidCorrector, axis_angle_rotation, point_plane_distance,
)

from .stability import support_margin

REST_SPEED = 0.01        # radii per frame, matching the resting_frames metric
CONTACT_BAND = 0.02      # radii; "touching" for rest detection
TIP_DEGREES = tuple(range(2, 62, 2))   # candidate tip angles, both directions
RAMP_FRAMES = 5          # frames over which a correction is eased in


@dataclass
class ProjectionResult:
    position: Tensor
    com: Tensor
    rotation: Tensor
    applied: Tensor          # [B] whether a correction was made
    tip_degrees: Tensor      # [B] size of the correction
    first_rest_frame: Tensor  # [B]


def predicted_rest_frames(
    position: Tensor, com: Tensor, radius: Tensor, point_mask: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
) -> Tensor:
    """Rest inferred from PREDICTIONS only -- no ground truth at inference."""
    normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)
    distance = point_plane_distance(position, boundary_point, normal)
    valid = point_mask[:, None, :, None] & boundary_mask[:, None, None, :]
    nearest = distance.masked_fill(~valid, torch.inf).amin((2, 3)) / radius[:, None]
    touching = nearest <= CONTACT_BAND
    speed = torch.linalg.vector_norm(
        com[:, 1:] - com[:, :-1], dim=-1,
    ) / radius[:, None]
    slow = torch.cat((torch.zeros_like(speed[:, :1], dtype=torch.bool),
                      speed <= REST_SPEED), 1)
    return touching & slow


def _dominant_plane(position, point_mask, boundary_point, normal, boundary_mask):
    """Plane the body is closest to, and its normal, for one frame. [B,...]"""
    distance = point_plane_distance(position, boundary_point, normal)
    valid = point_mask[..., None] & boundary_mask[:, None, :]
    masked = distance.masked_fill(~valid, torch.inf)
    plane = masked.amin(1).argmin(-1)
    chosen = torch.gather(
        normal, 1, plane[:, None, None].expand(-1, 1, 3),
    ).squeeze(1)
    chosen_distance = torch.gather(
        masked, 2, plane[:, None, None].expand(-1, masked.shape[1], 1),
    ).squeeze(2)
    return chosen, chosen_distance


def project_to_stable_pose(
    position: Tensor, com: Tensor, rotation: Tensor, reference_shape: Tensor,
    radius: Tensor, point_mask: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
    margin_target: float = 1.0,
) -> ProjectionResult:
    """Tip a resting body onto a supportable pose. Batch of one episode each."""
    batch, frames = position.shape[0], position.shape[1]
    device, dtype = position.device, position.dtype
    normal = F.normalize(boundary_normal, dim=-1, eps=1e-8)

    resting = predicted_rest_frames(
        position, com, radius, point_mask, boundary_point, normal, boundary_mask,
    )
    margin, has_contact = support_margin(
        position, com, point_mask, radius, boundary_point, normal, boundary_mask,
    )
    needs = resting & has_contact & (margin > margin_target)

    index = torch.arange(frames, device=device)
    first = torch.where(
        needs.any(1),
        torch.where(needs, index, torch.full_like(index, frames)).amin(1),
        torch.full((batch,), frames, device=device),
    )

    out_position, out_com, out_rotation = position.clone(), com.clone(), rotation.clone()
    applied = torch.zeros(batch, dtype=torch.bool, device=device)
    tip_size = torch.zeros(batch, dtype=dtype, device=device)

    for b in range(batch):
        start = int(first[b])
        if start >= frames:
            continue
        frame_position = position[b, start][None]
        frame_com = com[b, start][None]
        plane_normal, plane_distance = _dominant_plane(
            frame_position, point_mask[b][None],
            boundary_point[b][None], normal[b][None], boundary_mask[b][None],
        )
        # Pivot about the contact footprint: the body topples over its edge.
        weight = (
            (plane_distance <= CONTACT_BAND * radius[b]) & point_mask[b][None]
        ).to(dtype)
        if float(weight.sum()) < 1.0:
            continue
        pivot = (weight[..., None] * frame_position).sum(1) / weight.sum(
            1, keepdim=True
        ).clamp_min(1.0)

        # Tip direction: the body falls the way its centre of mass overhangs.
        along = ((frame_com - pivot) * plane_normal).sum(-1, keepdim=True)
        overhang = (frame_com - pivot) - along * plane_normal
        if float(torch.linalg.vector_norm(overhang)) < 1e-8:
            continue
        direction = F.normalize(overhang, dim=-1, eps=1e-8)
        axis = torch.linalg.cross(plane_normal, direction, dim=-1)
        axis = F.normalize(axis, dim=-1, eps=1e-8)

        # Search both senses, smallest angle that becomes supportable.
        angles = torch.tensor(
            [math.radians(d) for d in TIP_DEGREES], device=device, dtype=dtype,
        )
        candidates = torch.cat((angles, -angles))
        tips = axis_angle_rotation(candidates[:, None] * axis)
        shifted = (frame_position - pivot[:, None]) @ tips + pivot[:, None]
        shifted_com = ((frame_com - pivot)[:, None] @ tips).squeeze(1) + pivot

        # Re-seat with the pipeline's own multi-plane projection, so every
        # active plane is resolved simultaneously and non-penetration is
        # preserved exactly as the deployed safeguard does it.
        candidate_rotation = rotation[b, start][None] @ tips
        shifted_com, shifted, _ = GaussianContactRigidCorrector._project(
            shifted_com, candidate_rotation,
            reference_shape[b][None].expand(len(candidates), -1, -1),
            point_mask[b][None].expand(len(candidates), -1),
            boundary_point[b][None].expand(len(candidates), -1, -1),
            normal[b][None].expand(len(candidates), -1, -1),
            boundary_mask[b][None].expand(len(candidates), -1),
        )

        candidate_margin, candidate_contact = support_margin(
            shifted[:, None], shifted_com[:, None],
            point_mask[b][None].expand(len(candidates), -1),
            radius[b][None].expand(len(candidates)),
            boundary_point[b][None].expand(len(candidates), -1, -1),
            normal[b][None].expand(len(candidates), -1, -1),
            boundary_mask[b][None].expand(len(candidates), -1),
        )
        candidate_margin = candidate_margin[:, 0]
        stable = candidate_contact[:, 0] & (candidate_margin <= margin_target)
        if bool(stable.any()):
            # smallest tip that works
            order = candidates.abs().argsort()
            pick = int(order[stable[order]][0])
        else:
            pick = int(candidate_margin.argmin())
            if candidate_margin[pick] >= margin[b, start]:
                continue  # no candidate improves on doing nothing

        # Ease in so the trajectory does not visibly jump at `start`, and run
        # every frame through the multi-plane projection so non-penetration
        # holds during the ramp as well as after it.
        span = list(range(start, frames))
        blends = torch.tensor(
            [min((t - start + 1) / RAMP_FRAMES, 1.0) for t in span],
            device=device, dtype=dtype,
        )
        partial = axis_angle_rotation(
            blends[:, None] * candidates[pick] * axis
        )
        turned_com = (
            (com[b, span] - pivot[0])[:, None] @ partial
        ).squeeze(1) + pivot[0]
        turned_rotation = rotation[b, span] @ partial
        seated_com, seated_position, _ = GaussianContactRigidCorrector._project(
            turned_com, turned_rotation,
            reference_shape[b][None].expand(len(span), -1, -1),
            point_mask[b][None].expand(len(span), -1),
            boundary_point[b][None].expand(len(span), -1, -1),
            normal[b][None].expand(len(span), -1, -1),
            boundary_mask[b][None].expand(len(span), -1),
        )
        out_position[b, span] = seated_position
        out_com[b, span] = seated_com
        out_rotation[b, span] = turned_rotation
        applied[b] = True
        tip_size[b] = candidates[pick].abs() * 180.0 / math.pi

    return ProjectionResult(
        position=out_position, com=out_com, rotation=out_rotation,
        applied=applied, tip_degrees=tip_size, first_rest_frame=first,
    )
