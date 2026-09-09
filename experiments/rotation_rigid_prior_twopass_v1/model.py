"""Isolated physical trunk repairing the two confirmed rotation failures.

This file deliberately owns a separate architecture contract. It does not
modify or subclass the deployed ``V5SharedPhysicalModel`` and cannot load its
checkpoints.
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
from dino_mechanics_memory.physical_backbone import PhysicalBlock, PointDINOProjection
from dino_mechanics_memory.rotation_kabsch import (
    Direct9DAbsoluteRotation,
    PointwiseKabschRotation,
)
from dino_mechanics_memory.trajectory_dataset import MODEL_INPUT_KEYS


@dataclass
class TwoPassPhysicalOutput:
    com: Tensor
    ballistic_com: Tensor
    observed_step_rotation: Tensor
    rigid_prior_rotation: Tensor
    rigid_prior_position: Tensor
    provisional_rotation: Tensor
    provisional_offset: Tensor
    provisional_confidence: Tensor
    final_rotation: Tensor
    final_offset: Tensor
    final_confidence: Tensor
    rotation: Tensor
    position: Tensor
    physical_hidden: Tensor
    final_raw_matrix: Tensor | None = None


class TorqueContactToken(nn.Module):
    """Explicit per-point contact geometry for transferable angular response.

    The existing boundary graph already carries distance, normal velocity and
    tangent velocity.  This ablation adds the missing object-centric terms:
    lever arm, an impact-torque proxy, and the reference-shape inertia tensor.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        # normal 3, distance 1, normal velocity 1, tangent 3, lever 3,
        # torque proxy 3, symmetric inertia 6 = 20 scalars.
        self.net = nn.Sequential(
            nn.LayerNorm(20), nn.Linear(20, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self, position: Tensor, com: Tensor, reference_shape: Tensor,
        point_mask: Tensor, radius: Tensor, boundary_point: Tensor,
        boundary_normal: Tensor, boundary_velocity: Tensor,
        boundary_mask: Tensor,
    ) -> Tensor:
        normal = torch.nn.functional.normalize(boundary_normal, dim=-1, eps=1e-8)
        relative = position[:, :, :, None] - boundary_point[:, None, None]
        signed = torch.einsum("btnmi,bmi->btnm", relative, normal)
        valid = boundary_mask[:, None, None] & point_mask[:, None, :, None]
        nearest = signed.abs().masked_fill(~valid, torch.inf).argmin(-1)

        def select(values: Tensor) -> Tensor:
            expanded = values[:, None, None].expand(
                -1, position.shape[1], position.shape[2], -1, -1,
            )
            index = nearest[..., None, None].expand(-1, -1, -1, 1, 3)
            return torch.gather(expanded, 3, index).squeeze(3)

        selected_normal = select(normal)
        selected_boundary_velocity = select(boundary_velocity)
        selected_distance = torch.gather(signed, -1, nearest[..., None]).squeeze(-1)
        previous = torch.cat((position[:, :1], position[:, :-1]), 1)
        velocity = (position - previous - selected_boundary_velocity) / radius[:, None, None, None]
        normal_velocity = (velocity * selected_normal).sum(-1, keepdim=True)
        tangent = velocity - normal_velocity * selected_normal
        lever = (position - com[:, :, None]) / radius[:, None, None, None]
        approaching = (-normal_velocity).clamp_min(0) * selected_normal
        torque = torch.linalg.cross(lever, approaching, dim=-1)

        q = reference_shape / radius[:, None, None]
        weight = point_mask[..., None].to(q.dtype)
        covariance = torch.einsum("bni,bnj->bij", q * weight, q)
        covariance = covariance / weight.sum(1)[:, :, None].clamp_min(1)
        trace = covariance.diagonal(dim1=-2, dim2=-1).sum(-1)
        inertia = trace[:, None, None] * torch.eye(
            3, device=q.device, dtype=q.dtype,
        ) - covariance
        inertia6 = torch.stack((
            inertia[:, 0, 0], inertia[:, 1, 1], inertia[:, 2, 2],
            inertia[:, 0, 1], inertia[:, 0, 2], inertia[:, 1, 2],
        ), -1)[:, None, None].expand(-1, position.shape[1], position.shape[2], -1)
        features = torch.cat((
            selected_normal, (selected_distance / radius[:, None, None])[..., None],
            normal_velocity, tangent, lever, torque, inertia6,
        ), -1)
        return self.net(features) * point_mask[:, None, :, None]


def _masked_step_rotation(x0: Tensor, x1: Tensor, mask: Tensor) -> Tensor:
    """Proper row-vector Kabsch rotation from observed frame 0 to frame 1."""
    weight = mask.to(x0.dtype)
    normalizer = weight.sum(1, keepdim=True).clamp_min(1)
    centre0 = (x0 * weight[..., None]).sum(1, keepdim=True) / normalizer[..., None]
    centre1 = (x1 * weight[..., None]).sum(1, keepdim=True) / normalizer[..., None]
    source = x0 - centre0
    destination = x1 - centre1
    covariance = torch.einsum("bni,bn,bnj->bij", source, weight, destination)
    u, _, vh = torch.linalg.svd(covariance)
    correction = torch.ones(
        x0.shape[0], 3, device=x0.device, dtype=x0.dtype,
    )
    correction[:, -1] = torch.where(
        torch.linalg.det(u @ vh) < 0, -1.0, 1.0,
    )
    return u @ torch.diag_embed(correction) @ vh


def _rigid_rotation_prior(step_rotation: Tensor, frames: int) -> Tensor:
    """Integrate the observed small step while remaining exactly rigid."""
    step_vector = rotation_matrix_to_vector(step_rotation)
    horizon = torch.arange(
        1, frames + 1, device=step_rotation.device, dtype=step_rotation.dtype,
    )
    return rotation_vector_to_matrix(
        step_vector[:, None] * horizon[None, :, None]
    )


class RigidPriorTwoPassPhysicalModel(nn.Module):
    """From-scratch trunk with rigid tokens and pose-consistent boundaries.

    A1 repair: all future point tokens are reconstructed from analytic COM and
    a proper rotation of one fixed reference shape, so graph edge lengths do
    not shear under observed angular motion.

    A2 repair: a supervised provisional Kabsch pose constructs the boundary
    graph. A separate final Kabsch adapter consumes those boundary messages.
    The pose used for contact reasoning is therefore a real model output, not
    an unused internal rotation head.
    """

    contract_version = "rotation_rigid_prior_twopass_physical_v1"

    def __init__(
        self, hidden_dim: int = 128, frames: int = 59,
        dropout: float = 0.1, blocks: int = 4, heads: int = 4,
        boundary_message_dim: int = 32, boundary_top_k: int = 3,
        gradient_checkpointing: bool = True,
        visual_dim: int = 0, dino_dim: int = 384,
        final_rotation_head: str = "kabsch",
        contact_tokens: bool = False,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.frames = int(frames)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        # Optional appearance pathway. This trunk was built geometry-only: it
        # is handed `dino` and `dino_valid` and never reads them, so every
        # rotation experiment so far has been blind to appearance. visual_dim=0
        # preserves that exactly (same shapes, same contract, existing
        # checkpoints load unchanged); a positive value adds per-point DINO
        # features to the initial node encoding.
        self.visual_dim = int(visual_dim)
        self.contact_tokens = bool(contact_tokens)
        if self.contact_tokens:
            self.torque_contact_token = TorqueContactToken(hidden_dim)
        if self.visual_dim:
            self.dino_projection = PointDINOProjection(dino_dim, self.visual_dim)
            self.contract_version = (
                "rotation_rigid_prior_twopass_physical_v1_dino"
            )
        self.initial_node = nn.Sequential(
            nn.Linear(20 + self.visual_dim, hidden_dim), nn.SiLU(),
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
        self.provisional_kabsch = PointwiseKabschRotation(hidden_dim, hidden_dim)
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
        if final_rotation_head == "kabsch":
            self.final_kabsch = PointwiseKabschRotation(hidden_dim, hidden_dim)
        elif final_rotation_head == "direct9d":
            self.final_kabsch = Direct9DAbsoluteRotation(hidden_dim, hidden_dim)
            self.contract_version = (
                "rotation_rigid_prior_twopass_direct9d_absolute_v1"
            )
        else:
            raise ValueError(f"unknown final rotation head {final_rotation_head}")
        if self.contact_tokens:
            self.contract_version += "_torque_contact"
        for layer in (
            self.com_head[-1], self.boundary_to_point,
            self.boundary_to_com[-1],
        ):
            nn.init.zeros_(layer.weight)
            if getattr(layer, "bias", None) is not None:
                nn.init.zeros_(layer.bias)

    @staticmethod
    def _time(dt: Tensor, frames: int, dtype: torch.dtype) -> Tensor:
        offsets = torch.arange(
            1, frames + 1, device=dt.device, dtype=dtype,
        )
        frequencies = 2.0 ** torch.arange(
            16, device=dt.device, dtype=dtype,
        )
        angle = (
            math.pi * dt[:, None, None] * offsets[None, :, None]
            * frequencies[None, None]
        )
        return torch.cat((angle.sin(), angle.cos()), -1)

    def forward(self, **inputs) -> TwoPassPhysicalOutput:
        missing = set(MODEL_INPUT_KEYS) - inputs.keys()
        if missing:
            raise ValueError(f"two-pass physical input is missing {sorted(missing)}")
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
        if self.visual_dim:
            nodes = torch.cat(
                (nodes, self.dino_projection(inputs["dino"], inputs["dino_valid"])),
                -1,
            )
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

        com_prior = ballistic_com(
            x0, x1, point_mask, dt, gravity, self.frames,
        )
        observed_step_rotation = _masked_step_rotation(x0, x1, point_mask)
        rigid_prior_rotation = _rigid_rotation_prior(
            observed_step_rotation, self.frames,
        )
        rotated_shape = torch.einsum(
            "bni,btij->btnj", reference_shape, rigid_prior_rotation,
        )
        rigid_prior = com_prior[:, :, None] + rotated_shape
        time = self.time_projection(self._time(dt, self.frames, x0.dtype))
        token = torch.cat((
            initial[:, None].expand(-1, self.frames, -1, -1),
            rigid_prior,
            rigid_prior - x1[:, None],
            minimum_signed_boundary_distance(
                rigid_prior, boundaries["boundary_point"],
                boundaries["boundary_normal"], boundaries["boundary_mask"],
            )[..., None],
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
        observed_step = x1 - x0
        prior_gap = minimum_signed_boundary_distance(
            rigid_prior, boundaries["boundary_point"],
            boundaries["boundary_normal"], boundaries["boundary_mask"],
        )
        provisional_rotation, provisional_offset, provisional_confidence = (
            self.provisional_kabsch(
                hidden, reference_shape, observed_step, prior_gap,
                point_mask, radius,
            )
        )
        provisional_position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", reference_shape, provisional_rotation,
        )
        graph = self.boundary(
            hidden, provisional_position, point_mask, radius, **boundaries,
        )
        boundary_hidden = hidden + self.boundary_to_point(graph.point_message)
        if self.contact_tokens:
            boundary_hidden = boundary_hidden + self.torque_contact_token(
                provisional_position, com, reference_shape, point_mask, radius,
                boundaries["boundary_point"], boundaries["boundary_normal"],
                boundaries["boundary_velocity"], boundaries["boundary_mask"],
            )
        com_delta = 0.5 * radius[:, None, None] * torch.tanh(
            self.boundary_to_com(torch.cat((pooled, graph.global_message), -1))
        )
        com = com + com_delta
        com = com.clone()
        com[:, 0] = com_prior[:, 0]
        final_gap = minimum_signed_boundary_distance(
            provisional_position, boundaries["boundary_point"],
            boundaries["boundary_normal"], boundaries["boundary_mask"],
        )
        final_rotation, final_offset, final_confidence = self.final_kabsch(
            boundary_hidden, reference_shape, observed_step, final_gap,
            point_mask, radius,
        )
        position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", reference_shape, final_rotation,
        )
        return TwoPassPhysicalOutput(
            com=com,
            ballistic_com=com_prior,
            observed_step_rotation=observed_step_rotation,
            rigid_prior_rotation=rigid_prior_rotation,
            rigid_prior_position=rigid_prior,
            provisional_rotation=provisional_rotation,
            provisional_offset=provisional_offset,
            provisional_confidence=provisional_confidence,
            final_rotation=final_rotation,
            final_offset=final_offset,
            final_confidence=final_confidence,
            rotation=final_rotation,
            position=position,
            physical_hidden=boundary_hidden,
            final_raw_matrix=getattr(self.final_kabsch, "raw_matrix", None),
        )
