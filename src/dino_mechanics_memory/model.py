from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn

from .physical_trunk import V42RotationAwareSurrogate
from .trajectory_dataset import MODEL_INPUT_KEYS
from .floor_boundary_graph import (
    BOUNDARY_KEYS, GenericBoundaryGraph, floor_as_boundary,
    minimum_signed_boundary_distance,
)
from .rotation_kabsch import PointwiseKabschRotation


def masked_mean(value: Tensor, mask: Tensor, dim: int = 1) -> Tensor:
    weight = mask.to(value.dtype)
    while weight.ndim < value.ndim:
        weight = weight.unsqueeze(-1)
    return (value * weight).sum(dim) / weight.sum(dim).clamp_min(1)


def centered_reference(reference: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    centre = masked_mean(reference, mask)
    shape = reference - centre[:, None]
    radius = torch.linalg.vector_norm(shape, dim=-1).masked_fill(~mask, 0).amax(1).clamp_min(1e-6)
    return shape, centre, radius


def ballistic_com(x0: Tensor, x1: Tensor, mask: Tensor, dt: Tensor, gravity: Tensor, frames: int = 59) -> Tensor:
    """Analytic COM continuation from the two observed frames."""
    c0 = masked_mean(x0, mask)
    c1 = masked_mean(x1, mask)
    step = dt.reshape(-1, 1).clamp_min(1e-8)
    velocity = (c1 - c0) / step
    horizon = torch.arange(1, frames + 1, device=x1.device, dtype=x1.dtype)[None, :, None]
    seconds = horizon * step[:, None]
    return c1[:, None] + velocity[:, None] * seconds + 0.5 * gravity[:, None] * seconds.square()


def reconstruct_positions(com: Tensor, rotation: Tensor, reference_shape: Tensor, deformation: Tensor) -> Tensor:
    canonical = reference_shape[:, None] + deformation
    return com[:, :, None] + torch.einsum("btni,btij->btnj", canonical, rotation)


class V5SharedPhysicalModel(nn.Module):
    """Random-initialized trunk shared by ballistic-residual COM and rotation."""

    def __init__(self, hidden_dim: int = 128, frames: int = 59, dropout: float = 0.1, blocks: int = 4, heads: int = 4, boundary_message_dim: int = 32, boundary_top_k: int = 2):
        super().__init__()
        self.frames = frames
        self.hidden_dim = hidden_dim
        self.contract_version = "v5_generic_boundary_kabsch_physical_v1"
        self.core = V42RotationAwareSurrogate(
            local_mode="zero", hidden_dim=hidden_dim, blocks=blocks,
            heads=heads, dropout=dropout, frames=frames,
            local_trunk_alpha=0.0, gradient_checkpointing=True,
            rotation_parameterization="6d", rotation_attention=False,
            rotation_dynamics=False,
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
        nn.init.zeros_(self.boundary_to_point.weight)
        nn.init.zeros_(self.boundary_to_com[-1].weight)
        nn.init.zeros_(self.boundary_to_com[-1].bias)
        self.kabsch = PointwiseKabschRotation(hidden_dim, hidden_dim)

    def forward(self, **inputs):
        missing = set(MODEL_INPUT_KEYS) - inputs.keys()
        if missing:
            raise ValueError(f"shared physical input is missing {sorted(missing)}")
        output = self.core(**{key: inputs[key] for key in MODEL_INPUT_KEYS})
        boundaries = (
            {key: inputs[key] for key in BOUNDARY_KEYS}
            if all(key in inputs for key in BOUNDARY_KEYS)
            else floor_as_boundary(inputs["floor_z"])
        )
        reference_shape, _, radius = centered_reference(
            inputs["x1"], inputs["input_mask"],
        )
        graph = self.boundary(
            output.physical_hidden, output.position, inputs["input_mask"], radius,
            **boundaries,
        )
        expanded_mask = inputs["input_mask"][:, None].expand(
            -1, self.frames, -1,
        )
        pooled = masked_mean(output.physical_hidden, expanded_mask, dim=2)
        com_delta = 0.5 * radius[:, None, None] * torch.tanh(
            self.boundary_to_com(torch.cat((pooled, graph.global_message), -1))
        )
        com_delta = com_delta.clone()
        com_delta[:, 0] = 0
        com = output.com + com_delta
        observed_step = inputs["x1"] - inputs["x0"]
        ballistic_gap = minimum_signed_boundary_distance(
            output.ballistic_com[:, :, None] + reference_shape[:, None],
            boundaries["boundary_point"], boundaries["boundary_normal"],
            boundaries["boundary_mask"],
        )
        rotation, representation, _ = self.kabsch(
            output.physical_hidden + self.boundary_to_point(graph.point_message),
            reference_shape, observed_step, ballistic_gap,
            inputs["input_mask"], radius,
        )
        position = com[:, :, None] + torch.einsum(
            "bni,btij->btnj", reference_shape, rotation,
        )
        return replace(
            output, com=com, rotation=rotation,
            rotation_representation=representation, position=position,
            physical_hidden=(
                output.physical_hidden
                + self.boundary_to_point(graph.point_message)
            ),
        )

    def trunk_parameters(self):
        prefixes = ("initial_node.", "initial_graph.", "time_projection.", "token.", "blocks.")
        return [parameter for name, parameter in self.core.named_parameters() if name.startswith(prefixes)]

    def global_head_parameters(self):
        prefixes = ("v42_com_head.", "rotation_head.")
        return [parameter for name, parameter in self.core.named_parameters() if name.startswith(prefixes)]


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, value: Tensor) -> Tensor:
        return value + self.net(value)


@dataclass
class InteractionOutput:
    latent: Tensor
    contact_logits: Tensor
    event_time: Tensor


def build_interaction_context(
    reference_shape: Tensor, rigid_position: Tensor, point_mask: Tensor,
    floor_z: Tensor, physical_hidden: Tensor | None = None,
    boundary_point: Tensor | None = None,
    boundary_normal: Tensor | None = None,
    boundary_mask: Tensor | None = None,
) -> Tensor:
    """Deterministic causal point context shared by all interaction ablations."""
    radius = torch.linalg.vector_norm(reference_shape, dim=-1).masked_fill(
        ~point_mask, 0,
    ).amax(1).clamp_min(1e-6)
    q = reference_shape / radius[:, None, None]
    rigid = rigid_position / radius[:, None, None, None]
    if boundary_point is None or boundary_normal is None or boundary_mask is None:
        values = floor_as_boundary(floor_z)
        boundary_point = values["boundary_point"]
        boundary_normal = values["boundary_normal"]
        boundary_mask = values["boundary_mask"]
    normal = torch.nn.functional.normalize(boundary_normal, dim=-1, eps=1e-8)
    delta = rigid_position[:, :, :, None] - boundary_point[:, None, None]
    distance = torch.einsum("btnmi,bmi->btnm", delta, normal)
    distance = distance.masked_fill(~boundary_mask[:, None, None], torch.inf)
    floor = distance.amin(-1, keepdim=True) / radius[:, None, None, None]
    q_time = q[:, None].expand(-1, rigid.shape[1], -1, -1)
    features = [q_time, rigid, floor, q_time * rigid]
    if physical_hidden is not None:
        features.append(physical_hidden)
    return torch.cat(features, -1)


class V4HeadlessInteractionEncoder(nn.Module):
    """The V4 interaction trunk without unused contact and event-time heads."""

    def __init__(self, hidden_dim: int = 128, blocks: int = 4, dropout: float = 0.1, physical_dim: int = 0):
        super().__init__()
        self.physical_dim = int(physical_dim)
        self.contract_version = "v4_headless_interaction_ablation_v1"
        self.input = nn.Linear(10 + self.physical_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            ResidualBlock(hidden_dim, dropout) for _ in range(blocks)
        )

    def forward(self, reference_shape: Tensor, rigid_position: Tensor, point_mask: Tensor, floor_z: Tensor, physical_hidden: Tensor | None = None, boundary_point: Tensor | None = None, boundary_normal: Tensor | None = None, boundary_mask: Tensor | None = None) -> Tensor:
        if self.physical_dim and (
            physical_hidden is None or physical_hidden.shape[-1] != self.physical_dim
        ):
            raise ValueError("shared physical_hidden is required by the interaction encoder")
        value = self.input(build_interaction_context(
            reference_shape, rigid_position, point_mask, floor_z,
            physical_hidden, boundary_point, boundary_normal, boundary_mask,
        ))
        mask = point_mask[:, None, :, None].to(value.dtype)
        value = value * mask
        for block in self.blocks:
            value = block(value) * mask
        return value


class V4DirectInteractionContext(nn.Module):
    """Parameter-free control: feed causal physical context directly to memory."""

    def __init__(self, physical_dim: int = 0):
        super().__init__()
        self.physical_dim = int(physical_dim)
        self.output_dim = 10 + self.physical_dim
        self.contract_version = "v4_direct_interaction_context_ablation_v1"

    def forward(self, reference_shape: Tensor, rigid_position: Tensor, point_mask: Tensor, floor_z: Tensor, physical_hidden: Tensor | None = None, boundary_point: Tensor | None = None, boundary_normal: Tensor | None = None, boundary_mask: Tensor | None = None) -> Tensor:
        if self.physical_dim and (
            physical_hidden is None or physical_hidden.shape[-1] != self.physical_dim
        ):
            raise ValueError("shared physical_hidden is required by direct context")
        value = build_interaction_context(
            reference_shape, rigid_position, point_mask, floor_z,
            physical_hidden, boundary_point, boundary_normal, boundary_mask,
        )
        return value * point_mask[:, None, :, None].to(value.dtype)


class V5InteractionEncoder(nn.Module):
    """Causal pointwise latent with training-only contact/time auxiliaries."""

    def __init__(self, hidden_dim: int = 128, blocks: int = 4, dropout: float = 0.1, physical_dim: int = 0):
        super().__init__()
        self.physical_dim = int(physical_dim)
        self.contract_version = "v5_generic_boundary_interaction_v1"
        self.input = nn.Linear(10 + self.physical_dim, hidden_dim)
        self.blocks = nn.ModuleList(ResidualBlock(hidden_dim, dropout) for _ in range(blocks))
        self.contact_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))
        self.time_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1), nn.Tanh(),
        )

    def forward(self, reference_shape: Tensor, rigid_position: Tensor, point_mask: Tensor, floor_z: Tensor, physical_hidden: Tensor | None = None, boundary_point: Tensor | None = None, boundary_normal: Tensor | None = None, boundary_mask: Tensor | None = None) -> InteractionOutput:
        if self.physical_dim and (physical_hidden is None or physical_hidden.shape[-1] != self.physical_dim):
            raise ValueError("shared physical_hidden is required by the interaction encoder")
        value = self.input(build_interaction_context(
            reference_shape, rigid_position, point_mask, floor_z,
            physical_hidden, boundary_point, boundary_normal, boundary_mask,
        ))
        mask = point_mask[:, None, :, None].to(value.dtype)
        value = value * mask
        for block in self.blocks:
            value = block(value) * mask
        contact = self.contact_head(value).squeeze(-1).masked_fill(~point_mask[:, None], -20)
        expanded_mask = point_mask[:, None].expand(-1, value.shape[1], -1)
        pooled = masked_mean(value, expanded_mask, dim=2)
        event_time = self.time_head(pooled).squeeze(-1)
        return InteractionOutput(value, contact, event_time)
