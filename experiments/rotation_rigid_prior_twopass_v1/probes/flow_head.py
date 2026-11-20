"""Stage 5a: a flow-matching head that SAMPLES poses instead of averaging them.

WHY THIS SHAPE
`ROTATION_MULTIMODALITY_RESULTS_V1.md` established that the 43-45 deg plateau is
the conditional mean of a multimodal target, and that no selector -- learned or
geometric -- can pick the right mode, because mode choice is independent of the
observation (E16 at 0.96x chance; E17's every collapse rule losing to the single
head). So the goal here is NOT a lower point error. It is a calibrated
distribution: samples that are individually plausible, with a spread that matches
the 18.6 deg the data actually has.

DESIGN CHOICES, EACH TRACEABLE TO A MEASUREMENT

* Flow matching over the WHOLE horizon at once. Errors concentrate after contact,
  so long-horizon coherence matters more than short-horizon precision --
  ObjectForesight found the autoregressive variant better on the latter and worse
  on the former.

* Raw 9D rotation in the token, SVD only when sampling. Stage 3 measured the
  direct head LOSING by 9.92 deg under a point objective and WINNING by 3.14 under
  best-of-5, clearing its null by 60.21. A generative objective is exactly the
  non-mean objective that makes this the right head, and keeping SVD off the
  training graph avoids the conditioning fault in arXiv 2604.05414.

* BOTH channels are residuals on a physical prior: the COM on the ballistic
  trajectory, the rotation on the constant-angular-velocity extrapolation of the
  observed step. The network never spends capacity learning free-fall or steady
  rotation, and what it does model is the DEVIATION from them -- which is exactly
  where the multimodality lives, after contact. This is WorldParticle's
  prediction-correction split, and the same structure as the non-penetration
  corrector that already works here.

  The priors are physics derived from the two observed frames, not learned means,
  so anchoring on them does not reintroduce mean collapse. Anchoring on the
  rotation prior matters more than it looks: without it the flow has to generate
  a full SO(3) trajectory from noise, and a first smoke run did exactly that --
  83 deg error, worse than predicting no rotation at all.

* AdaLN-Zero conditioning with zero-initialised block outputs, so the model starts
  as the identity flow and departs from it only as it learns.

* Per-channel standardisation of the pose token, computed once on training data
  and then FROZEN (ObjectForesight does the same). This is not cosmetic. Measured
  on 10 training episodes, the raw channels are wildly mismatched:

      COM residual   std 10.27   absmax 53.0
      rotation 9D    std  0.53   absmax  1.0

  Flow matching regresses a velocity in token space with a plain squared error,
  so a channel 20x larger takes ~400x the gradient. Unstandardised, this head
  would train almost entirely on the COM and leave rotation -- the quantity the
  whole study is about -- effectively unsupervised, while the loss curve looked
  perfectly healthy. The statistics are registered buffers so they travel with
  the checkpoint and sampling cannot silently use different ones.

  (The COM residual is also heavy-tailed: the ballistic prior is far underground
  by frame 59, so the residual it is measured against is large late in the
  horizon. Standardisation fixes the scale, not the tail; if training proves
  unstable, clipping or a better COM reference is the next thing to try.)

THE FAILURE MODE THIS IS MOST EXPOSED TO
Hedging. A sampler can improve min-over-N purely by widening, exactly as random
jitter would -- which is why `e15_null_control` must be run against every
min-over-N number this head produces, and why predicted spread is a first-class
metric rather than a diagnostic. Spread converging toward 51 deg (Stage 2's K=8)
rather than 18.6 means the hedge was rebuilt in a more expensive form, and that
is a NEGATIVE result whatever the error column says.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .mixture_head import project_to_so3

# Per-frame pose token: COM residual on the ballistic prior (3) + rotation
# residual on the constant-angular-velocity prior (9), both in matrix space.
TOKEN_DIM = 12


def timestep_embedding(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding of the flow time. [B] -> [B, dim]."""
    half = dim // 2
    frequency = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half
    )
    angle = t[:, None] * frequency[None]
    return torch.cat((angle.sin(), angle.cos()), -1)


class AdaLNBlock(nn.Module):
    """Pre-norm transformer block, modulated by the flow time and conditioning.

    Zero-initialised gates mean the block is an identity map at initialisation,
    so training starts from the prior rather than from noise.
    """

    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True,
        )
        self.norm_mlp = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width),
        )
        # scale/shift/gate for each of the two sub-layers
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: Tensor, conditioning: Tensor) -> Tensor:
        parts = self.modulation(conditioning).chunk(6, dim=-1)
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = parts
        h = self.norm_attention(x) * (1 + scale_a) + shift_a
        attended, _ = self.attention(h, h, h, need_weights=False)
        x = x + gate_a * attended
        h = self.norm_mlp(x) * (1 + scale_m) + shift_m
        return x + gate_m * self.mlp(h)


class FlowMatchingPoseHead(nn.Module):
    """Rectified-flow velocity field over a whole pose trajectory.

    Conditioned per frame on trunk features, so the flow knows what the trunk
    saw at that moment without the trunk having to commit to a pose.
    """

    contract_version = "flow_matching_pose_head_v1"

    def __init__(
        self, condition_dim: int = 128, width: int = 256, blocks: int = 4,
        heads: int = 4, frames: int = 59, dropout: float = 0.0,
    ):
        super().__init__()
        self.frames = int(frames)
        self.width = int(width)
        self.token_in = nn.Linear(TOKEN_DIM, width)
        self.condition = nn.Sequential(
            nn.LayerNorm(condition_dim), nn.Linear(condition_dim, width),
            nn.SiLU(), nn.Linear(width, width),
        )
        self.time = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.position = nn.Parameter(torch.randn(1, frames, width) * 0.02)
        self.blocks = nn.ModuleList(
            AdaLNBlock(width, heads, dropout) for _ in range(blocks)
        )
        # Frozen token statistics; buffers so they are saved and restored with
        # the head and sampling cannot diverge from training.
        self.register_buffer("token_mean", torch.zeros(TOKEN_DIM))
        self.register_buffer("token_scale", torch.ones(TOKEN_DIM))
        self.norm_out = nn.LayerNorm(width, elementwise_affine=False)
        self.token_out = nn.Linear(width, TOKEN_DIM)
        nn.init.zeros_(self.token_out.weight)
        nn.init.zeros_(self.token_out.bias)

    @torch.no_grad()
    def fit_statistics(self, tokens: Tensor) -> None:
        """Freeze per-channel mean and scale from raw training tokens. [*,12]."""
        flat = tokens.reshape(-1, TOKEN_DIM)
        self.token_mean.copy_(flat.mean(0))
        self.token_scale.copy_(flat.std(0).clamp_min(1e-3))

    def normalise(self, token: Tensor) -> Tensor:
        return (token - self.token_mean) / self.token_scale

    def denormalise(self, token: Tensor) -> Tensor:
        return token * self.token_scale + self.token_mean

    def velocity(self, x: Tensor, t: Tensor, features: Tensor) -> Tensor:
        """Predicted dx/dt. x [B,T,12], t [B], features [B,T,condition_dim]."""
        conditioning = self.condition(features)
        conditioning = conditioning + self.time(
            timestep_embedding(t, self.width)
        )[:, None]
        h = self.token_in(x) + self.position[:, : x.shape[1]]
        for block in self.blocks:
            h = block(h, conditioning)
        return self.token_out(self.norm_out(h))

    @torch.no_grad()
    def sample(
        self, features: Tensor, samples: int = 8, steps: int = 16,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Euler-integrate the flow from noise. Returns [B, N, T, 12].

        Straight Euler rather than an adaptive solver: rectified flow paths are
        near-straight by construction, and a fixed small step count keeps the
        evaluation cost of N samples per episode affordable.
        """
        batch, frames, _ = features.shape
        wide = features[:, None].expand(-1, samples, -1, -1).reshape(
            batch * samples, frames, -1,
        )
        x = torch.randn(
            batch * samples, frames, TOKEN_DIM,
            device=features.device, dtype=features.dtype, generator=generator,
        )
        dt = 1.0 / steps
        for index in range(steps):
            t = torch.full(
                (batch * samples,), index * dt,
                device=features.device, dtype=features.dtype,
            )
            x = x + dt * self.velocity(x, t, wide)
        return self.denormalise(x.reshape(batch, samples, frames, TOKEN_DIM))


def encode_target(
    com: Tensor, rotation: Tensor, ballistic_com: Tensor, radius: Tensor,
    prior_rotation: Tensor,
) -> Tensor:
    """Ground truth as a pose token sequence. [B,T,12].

    Both channels are residuals on a physical prior, so the flow only ever has to
    represent what physics does not already give.
    """
    residual = (com - ballistic_com) / radius[:, None, None]
    turn = (rotation - prior_rotation).reshape(*rotation.shape[:2], 9)
    return torch.cat((residual, turn), -1)


def decode(token: Tensor, ballistic_com: Tensor, radius: Tensor,
           prior_rotation: Tensor):
    """Pose tokens back to (com, rotation). Rotation is projected to SO(3).

    `token` may carry a sample axis: [B,T,12] or [B,N,T,12].
    """
    if token.dim() == 4:
        count = token.shape[1]
        ballistic_com = ballistic_com[:, None].expand(-1, count, -1, -1)
        prior_rotation = prior_rotation[:, None].expand(-1, count, -1, -1, -1)
        radius_view = radius[:, None, None, None]
    else:
        radius_view = radius[:, None, None]
    com = token[..., :3] * radius_view + ballistic_com
    matrix = token[..., 3:].reshape(*token.shape[:-1], 3, 3) + prior_rotation
    return com, project_to_so3(matrix)


def raw_rotation(token: Tensor) -> Tensor:
    """The unprojected 3x3 block, for matrix-space losses. [...,3,3]."""
    return token[..., 3:].reshape(*token.shape[:-1], 3, 3)
