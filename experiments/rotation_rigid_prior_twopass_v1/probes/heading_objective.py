"""Heading-aware training terms, and the quantities needed to report on them.

WHY A SEPARATE HEADING TERM EXISTS AT ALL
A resting orientation splits into TILT -- which face points down -- and HEADING,
the spin about the world vertical. E24 measured heading's irreducible floor at
4.4 deg (95% CI [3.5, 5.4]) against tilt's 15.4 deg, yet the model sits 6.2x above
the heading floor and only 2.4x above the tilt one. E30 then priced the gap with an
oracle: correcting heading alone is worth 16.16 deg, and three different readouts of
the FROZEN trunk recovered about 9% of it.

That localises the failure in the representation rather than the readout, which is
what T8 tests: ask the trunk to encode heading during training, instead of bolting a
head onto a trunk that never had to.

THE GEOMETRY, IN THIS PROJECT'S ROW-VECTOR CONVENTION (p' = p @ R)
With M = R_pred^T R_true, a world-vertical post-rotation of the prediction gives

    trace(R_z(phi)^T M) = cos(phi)(M00 + M11) + sin(phi)(M01 - M10) + M22

so with c = M00 + M11, s = M01 - M10 and r = hypot(c, s):

    phi*      = atan2(s, c)      the best heading correction
    cos(phi*) = c / r            smooth, and 1 exactly when heading is right
    tilt      = arccos((r + M22 - 1) / 2)   what is left once heading is perfect

`best_heading` in e30 uses the same formula and was validated three ways there:
a pure heading offset is recovered to 6e-15 deg, phi* matches a 2001-point grid
search to 8e-11, and applying it never increased error over 300 random pairs.

TWO MECHANISMS, BECAUSE THEY TEST DIFFERENT CLAIMS
  `heading_residual_loss`  penalises 1 - cos(phi*) on the OUTPUT. Direct, cheap,
      and it shapes what the head emits.
  `HeadingAuxiliary`       a small classifier on the trunk's hidden state that must
      name the true heading bin. Gradients reach the trunk, so it shapes what the
      REPRESENTATION carries -- which is the hypothesis T8 is actually about.
The gate (e32) runs both against a matched control.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

EPSILON = 1e-6


def heading_parts(predicted: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """c, s, M22 from M = predicted^T target. Shapes [...,3,3] -> [...]."""
    m = predicted.transpose(-1, -2) @ target
    c = m[..., 0, 0] + m[..., 1, 1]
    s = m[..., 0, 1] - m[..., 1, 0]
    return c, s, m[..., 2, 2]


def heading_cosine(predicted: Tensor, target: Tensor) -> Tensor:
    """cos(phi*), differentiable. 1 when the heading component is already right."""
    c, s, _ = heading_parts(predicted, target)
    return c / torch.sqrt(c * c + s * s).clamp_min(EPSILON)


def heading_residual_loss(predicted: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Masked mean of 1 - cos(phi*), in [0, 2]. Zero when heading is exact."""
    value = 1.0 - heading_cosine(predicted, target)
    weight = mask.to(value.dtype)
    return (value * weight).sum() / weight.sum().clamp_min(1)


@torch.no_grad()
def split_angles(predicted: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Report-only: (full, tilt, heading) geodesic angles in degrees.

    `tilt` is the error that survives a perfect heading correction, and `heading`
    is |phi*|. They are complementary by construction rather than a projection of
    the error axis, so `full` is bounded below by `tilt`.
    """
    c, s, m22 = heading_parts(predicted, target)
    r = torch.sqrt(c * c + s * s)
    trace = c + m22                      # trace(M) = M00 + M11 + M22
    full = torch.arccos(((trace - 1.0) / 2.0).clamp(-1.0, 1.0))
    tilt = torch.arccos((((r + m22) - 1.0) / 2.0).clamp(-1.0, 1.0))
    heading = torch.atan2(s, c).abs()
    degrees = 180.0 / math.pi
    return full * degrees, tilt * degrees, heading * degrees


@torch.no_grad()
def true_heading_bin(target: Tensor, bins: int) -> Tensor:
    """Which heading bin the TRUE rotation falls in. [...,3,3] -> [...] int64.

    The target for the auxiliary head. Heading of a rotation on its own is the
    best heading-only approximation to it, which is the same atan2 taken against
    the identity rather than against a prediction.
    """
    c = target[..., 0, 0] + target[..., 1, 1]
    s = target[..., 0, 1] - target[..., 1, 0]
    angle = torch.atan2(s, c) % (2.0 * math.pi)
    index = (angle / (2.0 * math.pi) * bins).long()
    return index.clamp(0, bins - 1)


class HeadingAuxiliary(nn.Module):
    """Predicts the true heading bin from the trunk's per-frame hidden state.

    Deliberately small (two layers) so it cannot itself become the model: if
    heading becomes predictable, that has to be because the TRUNK changed, which
    is exactly what T8 claims. Point tokens are pooled with the input mask, the
    same pooling E30 read from, so a gain here is directly comparable to E30's
    frozen-readout failure.
    """

    def __init__(self, feature_dim: int, bins: int = 36, width: int = 128):
        super().__init__()
        self.bins = bins
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width), nn.SiLU(),
            nn.Linear(width, bins),
        )

    def forward(self, hidden: Tensor, point_mask: Tensor) -> Tensor:
        """hidden [B,T,N,F], point_mask [B,N] -> logits [B,T,bins]."""
        weight = point_mask[:, None, :, None].to(hidden.dtype)
        pooled = (hidden * weight).sum(2) / weight.sum(2).clamp_min(1)
        return self.net(pooled)


def auxiliary_loss(logits: Tensor, target: Tensor, mask: Tensor,
                   bins: int, kappa: float = 8.0) -> Tensor:
    """Cross-entropy against von Mises-smoothed heading bins.

    Smoothed rather than one-hot because heading is periodic: a neighbouring bin
    is nearly right, and hard labels would treat it as exactly as wrong as the
    opposite side of the circle.
    """
    index = true_heading_bin(target, bins)
    centres = torch.arange(bins, device=logits.device, dtype=logits.dtype)
    centres = centres * (2.0 * math.pi / bins)
    truth = index.to(logits.dtype) * (2.0 * math.pi / bins)
    soft = torch.exp(kappa * torch.cos(centres - truth[..., None]))
    soft = soft / soft.sum(-1, keepdim=True)
    value = -(soft * torch.log_softmax(logits, -1)).sum(-1)
    weight = mask.to(value.dtype)
    return (value * weight).sum() / weight.sum().clamp_min(1)
