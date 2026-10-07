"""R2a: a K-way rotation head trained winner-take-all.

WHAT THIS TESTS
E8 measured the target's own irreducible spread at 18.6 deg while the model sits
at 46.8. E9-E13 then failed to move validation off 43-45 deg with capacity, loss
metric, cohort weighting, training length, a perfect contact-timing oracle, two
angular parameterisations, or symmetry.

The world-model literature names a mechanism that predicts exactly that
signature: a deterministic predictor under a pointwise regression loss converges
to the CONDITIONAL MEAN of a multimodal target. The mean is then the correct
minimiser of our objective, so better optimisation -- more parameters, more
steps, a different metric -- finds it more precisely and never leaves it.

It also predicts our other failure. The conditional mean of "topples left" and
"topples right" is "balanced on edge", which is the impossible-balance resting
pose the renders showed and `support_polygon.py` scores as unsupportable. If
mean collapse is real, the rotation plateau and the balance poses are one bug.

THE TEST
Let the model emit K poses instead of one and grade only its best (relaxed
winner-take-all). If the target is genuinely multimodal and a single head was
averaging over the modes, min-over-K drops sharply below 43 deg. If it does not
move, mean collapse is not what is happening here and the generative rebuild is
not justified.

WHAT IS DELIBERATELY HELD FIXED
Exactly one thing changes: the number of final-pose heads. Same trunk, same
provisional pose, same boundary graph, same loss terms, same optimiser, same
episodes, same seed, same passes per episode. In particular the Kabsch/SVD
pathway is left in place -- it is a separate fault (R1) and mixing the two would
make neither readable.

CAPACITY IS CONTROLLED
The K heads share the body MLP and split only the two output projections, so
K=5 adds ~5*(128*3 + 128*1) = ~2.6k parameters to a ~2M model. E11 found 4x
capacity made things WORSE, so any improvement here cannot be read as "more
parameters helped".

THE FAILURE MODE TO WATCH
Naive WTA collapses: one head wins every episode, the others never receive
gradient and stay at initialisation. Two guards, both necessary:

  1. Relaxed WTA (Rupprecht et al.): the winner takes (1 - epsilon), the losers
     share epsilon, so a losing head keeps a gradient and can win later.
  2. `mode_spread_degrees` is reported at every checkpoint. If the spread is
     ~0 the heads are duplicates and the experiment DID NOT RUN -- a flat
     min-over-K would then say nothing about mean collapse. Read the spread
     before reading the result.

Symmetry breaking matters for the same reason. The single-head module
zero-initialises its output layers, which makes all K heads identical functions
with identical gradients forever. They are given small random initialisation
instead, which keeps the useful property that every head starts near the
identity rotation while making them distinguishable.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.rotation_kabsch import weighted_kabsch

DEG = 180.0 / math.pi


def project_to_so3(matrix: Tensor) -> Tensor:
    """SVD retraction onto SO(3), the maximum-likelihood projection under
    isotropic noise. Done on CPU so MPS and CPU agree bit for bit."""
    device = matrix.device
    u, _, vh = torch.linalg.svd(matrix.cpu())
    correction = torch.ones(*matrix.shape[:-2], 3, dtype=matrix.dtype)
    correction[..., -1] = torch.where(
        torch.linalg.det(u @ vh) < 0, -1.0, 1.0,
    )
    return (u @ torch.diag_embed(correction) @ vh).to(device)


def chordal_mean(rotation: Tensor) -> Tensor:
    """Frechet mean under the chordal metric: average, then project to SO(3).

    `rotation` is [B, K, ...,3,3]; the mean is taken over K. This is the
    single pose a mixture "commits to", and the quantity that stays comparable
    with every earlier single-head measurement.
    """
    if rotation.shape[1] == 1:
        return rotation[:, 0]
    return project_to_so3(rotation.mean(1))


class MixtureKabschRotation(nn.Module):
    """K poses from one shared body; drop-in for PointwiseKabschRotation.

    Returns the chordal mean so the surrounding model is unchanged, and stashes
    the full [B,K,T,3,3] stack on `self.stack` for the winner-take-all loss.
    At K=1 the mean is the head itself, so the baseline arm runs the original
    computation exactly.
    """

    contract_version = "mixture_weighted_kabsch_rotation_v1"

    def __init__(
        self, physical_dim: int = 128, hidden_dim: int = 128,
        max_offset: float = 1.0, heads: int = 5, init_scale: float = 1e-3,
    ):
        super().__init__()
        self.max_offset = float(max_offset)
        self.heads = int(heads)
        self.body = nn.Sequential(
            nn.LayerNorm(physical_dim + 7),
            nn.Linear(physical_dim + 7, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.motion = nn.ModuleList(
            nn.Linear(hidden_dim, 3) for _ in range(self.heads)
        )
        self.confidence = nn.ModuleList(
            nn.Linear(hidden_dim, 1) for _ in range(self.heads)
        )
        for motion, confidence in zip(self.motion, self.confidence):
            # Small random rather than zero: identical heads have identical
            # gradients and can never separate, which would silently turn the
            # mixture back into a single head.
            nn.init.normal_(motion.weight, std=init_scale)
            nn.init.zeros_(motion.bias)
            nn.init.normal_(confidence.weight, std=init_scale)
            nn.init.zeros_(confidence.bias)
        self.stack: Tensor | None = None
        # Per-head confidences, kept so E17 can ask whether the model has any
        # internal signal about which of its own answers to trust.
        self.confidence_stack: Tensor | None = None

    def forward(
        self, physical_hidden: Tensor, reference_shape: Tensor,
        observed_step: Tensor, floor_gap: Tensor, point_mask: Tensor,
        radius: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        frames = physical_hidden.shape[1]
        normalized_reference = reference_shape / radius[:, None, None]
        normalized_step = observed_step / radius[:, None, None]
        features = torch.cat((
            physical_hidden,
            normalized_reference[:, None].expand(-1, frames, -1, -1),
            normalized_step[:, None].expand(-1, frames, -1, -1),
            floor_gap[..., None] / radius[:, None, None, None],
        ), -1)
        hidden = self.body(features)
        source = normalized_reference[:, None].expand(
            -1, frames, -1, -1,
        )
        rotations, offsets, confidences = [], [], []
        for motion, confidence_head in zip(self.motion, self.confidence):
            offset = self.max_offset * torch.tanh(motion(hidden))
            confidence = torch.sigmoid(confidence_head(hidden).squeeze(-1))
            confidence = confidence * point_mask[:, None].to(confidence.dtype)
            rotations.append(weighted_kabsch(source, source + offset, confidence))
            offsets.append(offset)
            confidences.append(confidence)
        self.stack = torch.stack(rotations, 1)
        self.confidence_stack = torch.stack(confidences, 1)
        return (
            chordal_mean(self.stack),
            torch.stack(offsets, 1).mean(1),
            torch.stack(confidences, 1).mean(1),
        )


class MixtureDirect9DRotation(nn.Module):
    """K unconstrained 3x3 matrices from one shared body.

    The direct counterpart of MixtureKabschRotation, for the Stage 3 cell that
    crosses the pose head against the objective. Keeps SVD off the training
    graph exactly as the single-head Direct9D does -- `stack` is projected from
    a DETACHED raw matrix and is for metrics and winner selection only, while
    `raw_stack` stays differentiable and is what the loss must consume.

    Why a mixture of direct heads is worth testing at all: squared Frobenius on
    an unconstrained matrix has E[R] as its exact minimiser, so a SINGLE direct
    head is the purest possible mean-estimator -- which is why the R1 run landed
    it at 46.7, right on the chordal mean. Under a winner-take-all objective
    that pathology should disappear, because no head is being asked for a mean.
    That is the prediction Stage 3 exists to test.
    """

    contract_version = "mixture_direct_9d_absolute_rotation_v1"

    def __init__(
        self, physical_dim: int = 128, hidden_dim: int = 128,
        heads: int = 5, init_scale: float = 1e-3,
    ):
        super().__init__()
        self.heads = int(heads)
        self.body = nn.Sequential(
            nn.LayerNorm(physical_dim + 7),
            nn.Linear(physical_dim + 7, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.matrix = nn.ModuleList(
            nn.Linear(hidden_dim, 9) for _ in range(self.heads)
        )
        for index, layer in enumerate(self.matrix):
            # Every head starts at the identity rotation, with a small random
            # perturbation so the K heads are distinguishable functions. Exactly
            # zero would make their gradients identical forever.
            nn.init.normal_(layer.weight, std=init_scale)
            with torch.no_grad():
                layer.bias.copy_(torch.eye(3).reshape(-1))
                if index:
                    layer.bias.add_(torch.randn(9) * init_scale)
        self.stack: Tensor | None = None
        self.raw_stack: Tensor | None = None
        self.confidence_stack: Tensor | None = None

    def forward(
        self, physical_hidden: Tensor, reference_shape: Tensor,
        observed_step: Tensor, floor_gap: Tensor, point_mask: Tensor,
        radius: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        frames = physical_hidden.shape[1]
        normalized_reference = reference_shape / radius[:, None, None]
        normalized_step = observed_step / radius[:, None, None]
        features = torch.cat((
            physical_hidden,
            normalized_reference[:, None].expand(-1, frames, -1, -1),
            normalized_step[:, None].expand(-1, frames, -1, -1),
            floor_gap[..., None] / radius[:, None, None, None],
        ), -1)
        hidden = self.body(features)
        weight = point_mask[:, None, :, None].to(hidden.dtype)
        pooled = (hidden * weight).sum(2) / weight.sum(2).clamp_min(1)

        raw = torch.stack(
            [layer(pooled).reshape(*pooled.shape[:-1], 3, 3)
             for layer in self.matrix], 1,
        )
        self.raw_stack = raw
        self.stack = project_to_so3(raw.detach())
        self.confidence_stack = point_mask[:, None, None].expand(
            -1, self.heads, frames, -1,
        ).to(hidden.dtype)
        offset = torch.zeros(
            *physical_hidden.shape[:-1], 3,
            device=physical_hidden.device, dtype=physical_hidden.dtype,
        )
        return (
            chordal_mean(self.stack),
            offset,
            point_mask[:, None].expand(-1, frames, -1).to(hidden.dtype),
        )


def voronoi_nll(stack: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor,
                bandwidth_degrees: float) -> torch.Tensor:
    """Negative log-likelihood of the truth under a Voronoi-WTA kernel density.

    A kernel sits on each hypothesis and is truncated to its own Voronoi cell, so
    the truth is scored only by the hypothesis that owns it -- which is what makes
    the estimator consistent with how WTA trained the heads. Uniform mixture
    weights, since cluster mass is reported separately.
    """
    heads = stack.shape[1]
    scale = bandwidth_degrees / DEG
    distance = rotation_geodesic(stack, truth[:, None])            # [B,K,T]
    # Truncation to the owning cell = take the nearest hypothesis per frame.
    nearest = distance.amin(1)
    # von Mises-Fisher-like kernel on SO(3), normalised by the cell count.
    log_density = -0.5 * (nearest / scale) ** 2 - math.log(heads) - 3 * math.log(scale)
    weight = valid.to(stack.dtype)
    # Returns a TENSOR, not a float. The body was always differentiable --
    # rotation_geodesic, amin, arithmetic, no detach and no numpy -- and the
    # float() cast was the only thing standing between this and being usable as a
    # training loss. See e62, which trains against it.
    return -(log_density * weight).sum() / weight.sum().clamp_min(1)
