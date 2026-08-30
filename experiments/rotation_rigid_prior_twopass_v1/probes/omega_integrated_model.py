"""Two-pass trunk whose rotation is an INTEGRATED angular velocity.

Motivation (see `docs/ROTATION_BOTTLENECK_PROBE_RESULTS_V1.md`):

* E1b measured that the deployed rotation head emits a flat `0.4-1.0` deg/frame
  against a rigid target that runs `8.0 -> 0.6` deg/frame. Rotation is predicted
  as 59 independent absolute orientations, so "tumble, impact, settle" has no
  representation at all and the model defaults to a horizon-averaged constant.
* The observed inter-frame rotation predicts H1 to `1.1` deg where the trained
  model scores `18.8` deg, so the signal is present and unused.
* E4's `omega_residual` arm showed that composing on a *fixed* integrated prior
  fails (66.33 vs 49.88 deg): the prior accumulates ~470 deg by H59 and the
  learned residual cannot subtract it back off.

The difference here is that the network *controls* angular velocity at every
step instead of being handed a divergent trajectory to cancel:

```text
omega_t = gate_t * omega_observed + delta_t
R_t     = R_{t-1} @ Exp(omega_t)          (row-vector convention)
```

`gate_t` is a per-frame scalar in (0, 1) initialised near 1, so the model starts
at free flight -- the regime where the prior is accurate -- and learns to damp
`omega` where it predicts contact. `delta_t` is a small zero-initialised
correction that can change the axis. Contact information reaches the gate
through the signed boundary distance, so damping can be contact-conditioned
rather than a fixed decay.

The two-pass structure of the baseline is retained and made pose-consistent:
the boundary graph is built at the *integrated* provisional pose rather than at
a rotation that is later discarded (P0.2), and both passes are supervised.

This file owns a separate architecture contract and cannot load any existing
checkpoint. Nothing in `src/` is modified.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from dino_mechanics_memory.canonical_geometry import (
    rotation_matrix_to_vector,
    rotation_vector_to_matrix,
)
from dino_mechanics_memory.deformation_ops import edge_validity, gather_neighbours
from dino_mechanics_memory.floor_boundary_graph import (
    BOUNDARY_KEYS,
    GenericBoundaryGraph,
    floor_as_boundary,
    minimum_signed_boundary_distance,
)
from dino_mechanics_memory.graph_model import GraphLayer, masked_mean
from dino_mechanics_memory.model import ballistic_com, centered_reference
from dino_mechanics_memory.physical_backbone import PhysicalBlock
from dino_mechanics_memory.trajectory_dataset import MODEL_INPUT_KEYS

# Reuse the baseline experiment's own helpers so the observed-omega prior is
# bit-identical between this arm and its control.
from ..model import (
    _masked_step_rotation as masked_step_rotation,
    _rigid_rotation_prior as rigid_rotation_prior,
)


@dataclass
class OmegaIntegratedOutput:
    com: Tensor
    ballistic_com: Tensor
    observed_step_rotation: Tensor
    observed_omega: Tensor
    rigid_prior_rotation: Tensor
    rigid_prior_position: Tensor
    provisional_rotation: Tensor
    provisional_omega: Tensor
    provisional_gate: Tensor
    provisional_offset: Tensor
    provisional_confidence: Tensor
    final_rotation: Tensor
    final_omega: Tensor
    final_gate: Tensor
    final_offset: Tensor
    final_confidence: Tensor
    rotation: Tensor
    position: Tensor
    physical_hidden: Tensor


def integrate_omega(omega: Tensor) -> Tensor:
    """R_t = R_{t-1} @ Exp(omega_t), returned for every t. [B,T,3] -> [B,T,3,3].

    Sequential composition, not a Lie-algebra cumulative sum: the latter is only
    correct when every step shares an axis, which is exactly what fails after an
    impact changes the rotation direction.
    """
    frames = omega.shape[1]
    steps = rotation_vector_to_matrix(omega)
    current = torch.eye(3, device=omega.device, dtype=omega.dtype)
    current = current.expand(omega.shape[0], 3, 3)
    rotations = []
    for index in range(frames):
        current = current @ steps[:, index]
        rotations.append(current)
    return torch.stack(rotations, dim=1)


class AngularVelocityHead(nn.Module):
    """Per-frame damping gate and axis correction on the observed omega."""

    def __init__(
        self, hidden_dim: int, gate_bias: float = 2.0, delta_scale: float = 0.2,
    ):
        super().__init__()
        self.gate_bias = float(gate_bias)
        self.delta_scale = float(delta_scale)
        self.body = nn.Sequential(
            nn.LayerNorm(hidden_dim + 2),
            nn.Linear(hidden_dim + 2, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.gate = nn.Linear(hidden_dim, 1)
        self.delta = nn.Linear(hidden_dim, 3)
        # Zero init => gate is sigmoid(gate_bias) and delta is exactly zero, so
        # the model *starts* near the observed free-flight prior. bias=2.0 gives
        # 0.88: still essentially free flight, but well off the sigmoid's flat
        # tail. At bias=4.0 (gate 0.982) the local sigmoid gradient is 0.018 and
        # a micro-overfit needed ~300 steps before the gate moved at all; at 2.0
        # it is 0.105, roughly 6x more responsive.
        for layer in (self.gate, self.delta):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(
        self, pooled: Tensor, gap: Tensor, observed_omega: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        features = torch.cat((pooled, gap, gap.clamp_max(0.0)), dim=-1)
        hidden = self.body(features)
        gate = torch.sigmoid(self.gate(hidden) + self.gate_bias)
        delta = self.delta_scale * torch.tanh(self.delta(hidden))
        omega = gate * observed_omega[:, None] + delta
        return omega, gate.squeeze(-1), delta


class OmegaIntegratedPhysicalModel(nn.Module):
    """Trunk with integrated angular velocity and a pose-consistent boundary graph."""

    contract_version = "rotation_omega_integrated_physical_v1"

    def __init__(
        self, hidden_dim: int = 128, frames: int = 59,
        dropout: float = 0.1, blocks: int = 4, heads: int = 4,
        boundary_message_dim: int = 32, boundary_top_k: int = 3,
        gate_bias: float = 2.0, delta_scale: float = 0.2,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.frames = int(frames)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.initial_node = nn.Sequential(
            nn.Linear(20, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.initial_graph = nn.ModuleList(
            GraphLayer(hidden_dim, 11) for _ in range(2)
        )
        self.time_projection = nn.Sequential(
            nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 32),
        )
        self.token = nn.Sequential(
            nn.Linear(hidden_dim + 39, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            PhysicalBlock(hidden_dim, heads, dropout) for _ in range(blocks)
        )
        self.com_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, 3),
        )
        self.provisional_omega = AngularVelocityHead(
            hidden_dim, gate_bias, delta_scale,
        )
        self.boundary = GenericBoundaryGraph(
            hidden_dim, boundary_message_dim, boundary_top_k,
        )
        self.boundary_to_point = nn.Linear(
            boundary_message_dim, hidden_dim, bias=False,
        )
        self.boundary_to_com = nn.Sequential(
            nn.LayerNorm(hidden_dim + boundary_message_dim),
            nn.Linear(hidden_dim + boundary_message_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, 3),
        )
        self.final_omega = AngularVelocityHead(
            hidden_dim, gate_bias, delta_scale,
        )
        for layer in (
            self.com_head[-1], self.boundary_to_point, self.boundary_to_com[-1],
        ):
            nn.init.zeros_(layer.weight)
            if getattr(layer, "bias", None) is not None:
                nn.init.zeros_(layer.bias)

    @staticmethod
    def _time(dt: Tensor, frames: int, dtype: torch.dtype) -> Tensor:
        offsets = torch.arange(1, frames + 1, device=dt.device, dtype=dtype)
        frequencies = 2.0 ** torch.arange(16, device=dt.device, dtype=dtype)
        angle = (
            math.pi * dt[:, None, None] * offsets[None, :, None]
            * frequencies[None, None]
        )
        return torch.cat((angle.sin(), angle.cos()), -1)

    def forward(self, **inputs) -> OmegaIntegratedOutput:
        missing = set(MODEL_INPUT_KEYS) - inputs.keys()
        if missing:
            raise ValueError(f"omega-integrated input is missing {sorted(missing)}")
        x0, x1 = inputs["x0"], inputs["x1"]
        point_mask = inputs["input_mask"]
        dt, gravity = inputs["dt"], inputs["gravity"]
        neighbour_indices = inputs["neighbour_indices"]
        neighbour_mask = inputs["neighbour_mask"]
        rest_edge_vectors = inputs["rest_edge_vectors"]
        rest_edge_lengths = inputs["rest_edge_lengths"]
        boundaries = (
            {key: inputs[key] for key in BOUNDARY_KEYS}
            if all(key in inputs for key in BOUNDARY_KEYS)
            else floor_as_boundary(inputs["floor_z"])
        )

        reference_shape, observed_com, radius = centered_reference(x1, point_mask)
        observed_velocity = (x1 - x0) / dt[:, None, None].clamp_min(1e-8)
        conditions = torch.cat((
            dt[:, None, None].expand(-1, x1.shape[1], 1),
            gravity[:, None].expand(-1, x1.shape[1], -1),
            x1[..., 2:3] - inputs["floor_z"][:, None, None],
        ), -1)
        nodes = torch.cat((
            x1, observed_velocity, x1 - observed_com[:, None], x0,
            x1 - x0, conditions,
        ), -1)
        initial = self.initial_node(nodes) * point_mask[..., None]
        neighbours = gather_neighbours(x1, neighbour_indices)
        neighbour_velocity = gather_neighbours(observed_velocity, neighbour_indices)
        initial_vectors = neighbours - x1[:, :, None]
        initial_lengths = torch.linalg.vector_norm(
            initial_vectors, dim=-1, keepdim=True,
        )
        initial_edges = torch.cat((
            rest_edge_vectors, initial_vectors, initial_lengths,
            neighbour_velocity - observed_velocity[:, :, None],
            initial_lengths / rest_edge_lengths[..., None].clamp_min(1e-8) - 1,
        ), -1)
        edge_mask = edge_validity(point_mask, neighbour_indices, neighbour_mask)
        for layer in self.initial_graph:
            initial = layer(
                initial, initial_edges, neighbour_indices, edge_mask,
            ) * point_mask[..., None]

        com_prior = ballistic_com(x0, x1, point_mask, dt, gravity, self.frames)
        observed_step_rotation = masked_step_rotation(x0, x1, point_mask)
        observed_omega = rotation_matrix_to_vector(observed_step_rotation)
        rigid_prior_rotation = rigid_rotation_prior(
            observed_step_rotation, self.frames,
        )
        rotated_shape = torch.einsum(
            "bni,btij->btnj", reference_shape, rigid_prior_rotation,
        )
        rigid_prior = com_prior[:, :, None] + rotated_shape
        time = self.time_projection(self._time(dt, self.frames, x0.dtype))
        prior_gap = minimum_signed_boundary_distance(
            rigid_prior, boundaries["boundary_point"],
            boundaries["boundary_normal"], boundaries["boundary_mask"],
        )
        token = torch.cat((
            initial[:, None].expand(-1, self.frames, -1, -1),
            rigid_prior,
            rigid_prior - x1[:, None],
            prior_gap[..., None],
            time[:, :, None].expand(-1, -1, x1.shape[1], -1),
        ), -1)
        hidden = self.token(token) * point_mask[:, None, :, None]

        batch, frames, points, _ = rigid_prior.shape
        flat_prior = rigid_prior.reshape(batch * frames, points, 3)
        flat_indices = neighbour_indices[:, None].expand(
            -1, frames, -1, -1,
        ).reshape(batch * frames, points, -1)
        vectors = gather_neighbours(flat_prior, flat_indices).reshape(
            batch, frames, points, -1, 3,
        ) - rigid_prior[:, :, :, None]
        lengths = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
        edge_features = torch.cat((
            rest_edge_vectors[:, None].expand(-1, frames, -1, -1, -1),
            vectors, lengths,
            lengths / rest_edge_lengths[:, None, :, :, None].clamp_min(1e-8) - 1,
        ), -1)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                hidden = checkpoint(
                    block, hidden, edge_features, neighbour_indices,
                    edge_mask, point_mask, use_reentrant=False,
                )
            else:
                hidden = block(
                    hidden, edge_features, neighbour_indices,
                    edge_mask, point_mask,
                )

        expanded_mask = point_mask[:, None].expand(-1, self.frames, -1)
        pooled = masked_mean(hidden, expanded_mask, dim=2)
        com = com_prior + self.com_head(pooled)
        com = com.clone()
        com[:, 0] = com_prior[:, 0]

        # Pass 1: integrate omega, build the boundary graph at THAT pose.
        normalized_prior_gap = (
            prior_gap.masked_fill(~point_mask[:, None], torch.inf).amin(2)
            / radius[:, None]
        ).clamp(-4.0, 4.0)[..., None]
        provisional_omega, provisional_gate, _ = self.provisional_omega(
            pooled, normalized_prior_gap, observed_omega,
        )
        provisional_rotation = integrate_omega(provisional_omega)
        provisional_position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", reference_shape, provisional_rotation,
        )
        graph = self.boundary(
            hidden, provisional_position, point_mask, radius, **boundaries,
        )
        boundary_hidden = hidden + self.boundary_to_point(graph.point_message)
        com_delta = 0.5 * radius[:, None, None] * torch.tanh(
            self.boundary_to_com(torch.cat((pooled, graph.global_message), -1))
        )
        com = com + com_delta
        com = com.clone()
        com[:, 0] = com_prior[:, 0]

        # Pass 2: re-estimate omega with boundary evidence at the pose above.
        final_gap = (
            minimum_signed_boundary_distance(
                provisional_position, boundaries["boundary_point"],
                boundaries["boundary_normal"], boundaries["boundary_mask"],
            ).masked_fill(~point_mask[:, None], torch.inf).amin(2)
            / radius[:, None]
        ).clamp(-4.0, 4.0)[..., None]
        boundary_pooled = masked_mean(boundary_hidden, expanded_mask, dim=2)
        final_omega, final_gate, _ = self.final_omega(
            boundary_pooled, final_gap, observed_omega,
        )
        final_rotation = integrate_omega(final_omega)
        position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", reference_shape, final_rotation,
        )
        zeros = provisional_omega.new_zeros(
            batch, frames, points, 3,
        )
        return OmegaIntegratedOutput(
            com=com,
            ballistic_com=com_prior,
            observed_step_rotation=observed_step_rotation,
            observed_omega=observed_omega,
            rigid_prior_rotation=rigid_prior_rotation,
            rigid_prior_position=rigid_prior,
            provisional_rotation=provisional_rotation,
            provisional_omega=provisional_omega,
            provisional_gate=provisional_gate,
            provisional_offset=zeros,
            provisional_confidence=point_mask[:, None].expand(
                -1, frames, -1,
            ).to(pooled.dtype),
            final_rotation=final_rotation,
            final_omega=final_omega,
            final_gate=final_gate,
            final_offset=zeros,
            final_confidence=point_mask[:, None].expand(
                -1, frames, -1,
            ).to(pooled.dtype),
            rotation=final_rotation,
            position=position,
            physical_hidden=boundary_hidden,
        )
