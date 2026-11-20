from __future__ import annotations
# Archived standalone experiment; E15d is the supported mixed diffusion path.

import math

import numpy as np
import torch
from torch import nn

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.kubric_clearance_diffusion_v1.evaluate_support_chart import kinematic_rest_mask
from experiments.realistic_box_support_diffusion_v1.core import (
    decode_boundary_chart,
    signed_plane_minimum,
)
from experiments.realistic_box_support_diffusion_v1.evaluate import support_badness
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import (
    enumerate_stable_poses,
)


DEG = 180 / math.pi


def repeat(value: torch.Tensor, samples: int) -> torch.Tensor:
    return value[:, None].expand(-1, samples, *value.shape[1:]).reshape(
        len(value) * samples, *value.shape[1:],
    )


@torch.no_grad()
def candidate_physics(
    path: torch.Tensor,
    source: dict[str, torch.Tensor],
    state: dict,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Decode E11 paths and expose C1-style, deployment-available diagnostics.

    ``path`` is [episode, sample, frame, 6].  No recorded future is used to
    construct the features or validity labels.  Recorded trajectories are only
    consulted later by the audit for error/jitter comparisons.
    """
    episodes, samples, frames, _ = path.shape
    flat = path.reshape(episodes * samples, frames, 6).to(device).float()
    batch = {key: repeat(value.to(device), samples) for key, value in source.items()}
    token = flat * state["token_scale"].to(device) + state["token_mean"].to(device)
    com, rotation, feasible = decode_boundary_chart(
        token,
        batch["observed_com"], batch["observed_rotation"], batch["radius"],
        batch["physics_reference"], batch["physics_boundary_point"],
        batch["physics_boundary_normal"], batch["physics_boundary_mask"],
    )
    gap_by_plane = signed_plane_minimum(
        com, rotation, batch["physics_reference"], batch["physics_boundary_point"],
        batch["physics_boundary_normal"], batch["physics_boundary_mask"],
        batch["radius"],
    )
    gap = gap_by_plane.amin(-1)
    previous_com = torch.cat((batch["observed_com"][:, None], com[:, :-1]), 1)
    speed = torch.linalg.vector_norm(com - previous_com, dim=-1) / batch["radius"][:, None]
    previous_rotation = torch.cat((batch["observed_rotation"][:, None], rotation[:, :-1]), 1)
    angle = rotation_geodesic(previous_rotation, rotation) * DEG
    rest = kinematic_rest_mask(
        com, rotation, gap, batch["observed_com"], batch["observed_rotation"],
        batch["radius"], speed_threshold=0.05, angular_threshold=10.0,
        minimum_frames=2,
    )
    event = rest.any(-1)
    valid_candidate = feasible.all(-1) & ~(gap < -1e-5).any(-1)
    physics_valid = valid_candidate & event

    # Stable support quality is heading-invariant.  It is computed from the
    # observed object's physics proxy and the generated terminal orientation.
    terminal = rotation[:, -1].reshape(episodes, samples, 3, 3).cpu().numpy()
    support_margin = torch.ones((episodes, samples), dtype=torch.float32)
    support_area = torch.zeros_like(support_margin)
    support_face = torch.full((episodes, samples), -1, dtype=torch.long)
    reference = source["physics_reference"].cpu().numpy()
    for row in range(episodes):
        poses = [pose for pose in enumerate_stable_poses(reference[row]) if pose["stable"]]
        if not poses:
            continue
        candidate_up = np.stack([-pose["normal"] for pose in poses])
        generated_up = terminal[row, :, :, 2]
        face = (generated_up @ candidate_up.T).argmax(-1)
        support_face[row] = torch.from_numpy(face)
        support_margin[row] = torch.tensor([poses[index]["margin"] for index in face])
        support_area[row] = torch.tensor([poses[index]["area"] for index in face])
    support_margin = support_margin.to(device).reshape(-1)
    support_area = support_area.to(device).reshape(-1)
    support_face = support_face.to(device).reshape(-1)
    support_valid = physics_valid & (support_margin <= -0.02) & (support_area >= 0.05)

    tail = max(1, frames // 4)
    tail_speed = speed[:, -tail:].mean(-1)
    tail_angle = angle[:, -tail:].mean(-1) / 180
    tail_gap = gap[:, -tail:].clamp_min(0).mean(-1)
    max_angle = angle.amax(-1) / 180
    base_energy = (
        tail_speed + tail_angle + tail_gap + max_angle
        + (~valid_candidate).float() * 100
    ).reshape(episodes, samples)
    physics_valid_group = physics_valid.reshape(episodes, samples)
    support_energy = support_badness(
        support_margin.reshape(episodes, samples),
        support_area.reshape(episodes, samples),
        physics_valid_group,
    )
    energy = base_energy + 0.1 * support_energy

    # Per-frame features let a learned ranker distinguish a real terminal rest
    # from a low average that hides a late spike. Candidate-level support and
    # validity values are repeated across time for temporal pooling.
    progress = torch.linspace(0, 1, frames, device=device)[None].expand(len(flat), -1)
    frame_features = torch.stack((
        speed, angle / 180, gap.clamp(-0.25, 0.25),
        (gap <= 0.02).float(), rest.float(), progress,
        support_margin[:, None].expand(-1, frames).clamp(-1, 1),
        support_area[:, None].expand(-1, frames),
        valid_candidate[:, None].expand(-1, frames).float(),
        event[:, None].expand(-1, frames).float(),
    ), -1).reshape(episodes, samples, frames, 10)

    def grouped(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(episodes, samples, *value.shape[1:]).cpu()

    return {
        "physics_feature": frame_features.cpu().half(),
        "com": grouped(com).float(),
        "rotation": grouped(rotation).float(),
        "gap": grouped(gap).float(),
        "speed": grouped(speed).float(),
        "angle": grouped(angle).float(),
        "rest": grouped(rest),
        "feasible": grouped(feasible),
        "valid_candidate": grouped(valid_candidate),
        "physics_valid": grouped(physics_valid),
        "support_valid": grouped(support_valid),
        "support_margin": grouped(support_margin),
        "support_area": grouped(support_area),
        "support_face": grouped(support_face),
        "energy": energy.cpu(),
    }


def gather(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    shape = (len(index), 1) + (1,) * (values.ndim - 2)
    expanded = index.reshape(shape).expand(len(index), 1, *values.shape[2:])
    return values.gather(1, expanded).squeeze(1)


def masked_standardize(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    safe = value.masked_fill(~mask, 0)
    count = mask.sum(-1, keepdim=True).clamp_min(1)
    mean = safe.sum(-1, keepdim=True) / count
    variance = ((value - mean).square() * mask).sum(-1, keepdim=True) / count
    return (value - mean) / variance.sqrt().clamp_min(1e-4)


def constrained_choice(
    learned_score: torch.Tensor,
    physics: dict[str, torch.Tensor],
    physics_margin: float,
) -> torch.Tensor:
    """Choose by E11d only inside a C1-quality trust region."""
    valid = physics["physics_valid"]
    energy = physics["energy"]
    best = energy.masked_fill(~valid, torch.inf).amin(-1, keepdim=True)
    trusted = valid & (energy <= best + physics_margin)
    # If no persistent-rest proposal exists, retain the least-bad deployable
    # physics fallback rather than silently choosing sample zero.
    fallback = energy.argmin(-1)
    learned = learned_score.masked_fill(~trusted, -torch.inf).argmax(-1)
    return torch.where(trusted.any(-1), learned, fallback)


class SettlingExpectationHead(nn.Module):
    """Predict whether the observation should have settled by the horizon."""

    def __init__(self, visual_dim: int, width: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(visual_dim), nn.Linear(visual_dim, width), nn.SiLU(),
            nn.Dropout(0.1), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1),
        )

    def forward(self, global_visual: torch.Tensor) -> torch.Tensor:
        return self.network(global_visual).squeeze(-1)


def state_aware_choice(
    learned_score: torch.Tensor,
    physics: dict[str, torch.Tensor],
    settling_probability: torch.Tensor,
    jitter_weight: float,
    settling_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend deformation evidence with universal and state-aware C1 terms.

    Penetration and isolated angular spikes are undesirable for every material.
    Persistent rest, low tail motion, low floating and broad support are weighted
    by an observation-conditioned probability that the forecast should already
    have settled.  This keeps early soft rebounds while recovering rigid rest.
    """
    angle = physics["angle"]
    mean_angle = angle.mean(-1)
    spike = (angle.amax(-1) - 3 * (mean_angle + 1.0)).clamp_min(0) / 180
    invalid = (~physics["valid_candidate"]).float()
    universal = spike + invalid

    frames = physics["speed"].shape[-1]
    tail = max(1, frames // 4)
    tail_speed = physics["speed"][..., -tail:].mean(-1)
    tail_angle = physics["angle"][..., -tail:].mean(-1) / 180
    tail_gap = physics["gap"][..., -tail:].clamp_min(0).mean(-1)
    no_rest = (~physics["rest"].any(-1)).float()
    weak_support = physics["rest"].any(-1) & ~physics["support_valid"]
    settling = (
        tail_speed + tail_angle + tail_gap
        + 0.2 * no_rest + 0.1 * weak_support.float()
    )

    mask = torch.ones_like(learned_score, dtype=torch.bool)
    learned_z = masked_standardize(learned_score, mask)
    universal_z = masked_standardize(universal, mask)
    settling_z = masked_standardize(settling, mask)
    score = (
        learned_z - jitter_weight * universal_z
        - settling_weight * settling_probability[:, None] * settling_z
    )
    return score.argmax(-1), score
