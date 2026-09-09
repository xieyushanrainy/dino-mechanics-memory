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

import torch
from torch import Tensor, nn

from dino_mechanics_memory.rotation_kabsch import weighted_kabsch


def chordal_mean(rotation: Tensor) -> Tensor:
    """Frechet mean under the chordal metric: average, then project to SO(3).

    `rotation` is [B, K, ...,3,3]; the mean is taken over K. This is the
    single pose a mixture "commits to", and the quantity that stays comparable
    with every earlier single-head measurement.
    """
    if rotation.shape[1] == 1:
        return rotation[:, 0]
    average = rotation.mean(1)
    # SVD projection is the maximum-likelihood retraction onto SO(3) under
    # isotropic noise. On MPS torch.linalg.svd falls back to CPU; doing it in
    # float32 on CPU explicitly keeps the result identical across devices.
    device = average.device
    u, _, vh = torch.linalg.svd(average.cpu())
    correction = torch.ones(
        *average.shape[:-2], 3, dtype=average.dtype,
    )
    correction[..., -1] = torch.where(
        torch.linalg.det(u @ vh) < 0, -1.0, 1.0,
    )
    return (u @ torch.diag_embed(correction) @ vh).to(device)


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
        return (
            chordal_mean(self.stack),
            torch.stack(offsets, 1).mean(1),
            torch.stack(confidences, 1).mean(1),
        )
