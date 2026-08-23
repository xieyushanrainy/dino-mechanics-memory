from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contact_corrector import point_plane_distance
from .canonical_geometry import rotation_chordal, rotation_matrix_to_vector
from .floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from .model import centered_reference, reconstruct_positions
from .rigidity_gate import masked_mean_std


DEDICATED_SOFT_ROOTS = {
    "v4_resimulation_runs_150_packaged",
    "v4_resimulation_runs_150_floor_only_packaged",
}


class CausalDinoGeometryGate(nn.Module):
    """Object material gate using only DINO and static shape features."""

    contract_version = "causal_dino_static_geometry_material_gate_v2"

    def __init__(
        self, dino_dim: int, geometry_dim: int,
        projection_dim: int = 64, hidden_dim: int = 64, dropout: float = 0.1,
    ):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.geometry_dim = int(geometry_dim)
        self.dino = nn.Sequential(
            nn.LayerNorm(dino_dim), nn.Linear(dino_dim, projection_dim), nn.SiLU(),
        )
        self.geometry = nn.Sequential(
            nn.LayerNorm(geometry_dim), nn.Linear(geometry_dim, projection_dim), nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * projection_dim),
            nn.Linear(2 * projection_dim, hidden_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )

    def forward(self, dino: Tensor, geometry: Tensor) -> Tensor:
        return self.classifier(torch.cat((self.dino(dino), self.geometry(geometry)), -1)).squeeze(-1)


class CausalDinoOnlyGate(nn.Module):
    """Material gate with no geometry, trajectory, force, or expert inputs."""

    contract_version = "causal_dino_only_material_gate_v3"

    def __init__(self, dino_dim: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(dino_dim), nn.Linear(dino_dim, hidden_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )

    def forward(self, dino: Tensor) -> Tensor:
        return self.classifier(dino).squeeze(-1)


@torch.no_grad()
def causal_dino_features(batch: dict) -> Tensor:
    point_mask = batch["input_mask"]
    return masked_mean_std(batch["dino"], point_mask & batch["dino_valid"], (1,))


@torch.no_grad()
def causal_material_features(batch: dict, global_output, reference_shape: Tensor, radius: Tensor):
    del global_output  # No predicted trajectory/force-dependent hidden state enters the gate.
    point_mask = batch["input_mask"]
    dino = causal_dino_features(batch)
    centred = reference_shape / radius[:, None, None]
    valid = point_mask[..., None]
    lower = centred.masked_fill(~valid, torch.inf).amin(1)
    upper = centred.masked_fill(~valid, -torch.inf).amax(1)
    geometry = torch.cat((lower, upper, radius[:, None]), -1)
    return dino, geometry


@torch.no_grad()
def legacy_material_features(batch: dict, global_output, reference_shape: Tensor, radius: Tensor):
    """Compatibility path for inspecting the superseded v1 gate only."""
    point_mask = batch["input_mask"]
    dino = masked_mean_std(batch["dino"], point_mask & batch["dino_valid"], (1,))
    physical_mask = point_mask[:, None].expand(-1, global_output.physical_hidden.shape[1], -1)
    physical = masked_mean_std(global_output.physical_hidden, physical_mask, (1, 2))
    centred = reference_shape / radius[:, None, None]
    valid = point_mask[..., None]
    lower = centred.masked_fill(~valid, torch.inf).amin(1)
    upper = centred.masked_fill(~valid, -torch.inf).amax(1)
    return dino, torch.cat((physical, lower, upper, radius[:, None]), -1)


@dataclass
class SoftReboundLoss:
    total: Tensor
    com: Tensor
    velocity: Tensor
    normal_velocity: Tensor
    rebound_velocity: Tensor
    rebound_apex: Tensor
    late_rest: Tensor
    support_gap: Tensor
    penetration: Tensor
    pre_contact_change: Tensor

    def metrics(self):
        return {name: value for name, value in self.__dict__.items() if name != "total"}


def soft_rebound_loss(
    output, target_position: Tensor, target_mask: Tensor,
    proposal_com: Tensor, radius: Tensor, observed_com: Tensor,
    boundary_point: Tensor, boundary_normal: Tensor, boundary_mask: Tensor,
    contact_fraction: float = 0.02,
) -> SoftReboundLoss:
    frame_valid = target_mask.any(2)
    target_com = (target_position * target_mask[..., None]).sum(2)
    target_com = target_com / target_mask.sum(2, keepdim=True).clamp_min(1)
    com_error = F.smooth_l1_loss(
        (output.com - target_com) / radius[:, None, None],
        torch.zeros_like(output.com), reduction="none", beta=0.02,
    ).sum(-1)
    com = (com_error * frame_valid).sum() / frame_valid.sum().clamp_min(1)

    target_previous = torch.cat((observed_com[:, None], target_com[:, :-1]), 1)
    output_previous = torch.cat((observed_com[:, None], output.com[:, :-1]), 1)
    target_velocity = (target_com - target_previous) / radius[:, None, None]
    output_velocity = (output.com - output_previous) / radius[:, None, None]
    velocity_error = F.smooth_l1_loss(
        output_velocity, target_velocity, reduction="none", beta=0.01,
    ).sum(-1)
    velocity = (velocity_error * frame_valid).sum() / frame_valid.sum().clamp_min(1)

    target_distance = point_plane_distance(target_position, boundary_point, boundary_normal)
    valid_boundary = target_mask[..., None] & boundary_mask[:, None, None]
    point_minimum = target_distance.masked_fill(~valid_boundary, torch.inf).amin(2)
    target_minimum, closest_plane = point_minimum.min(-1)
    contact = target_minimum <= contact_fraction * radius[:, None]
    occurred = contact.long().cumsum(1).gt(0)
    normals = F.normalize(boundary_normal, dim=-1, eps=1e-8)
    selected_normal = torch.gather(
        normals[:, None].expand(-1, target_position.shape[1], -1, -1), 2,
        closest_plane[..., None, None].expand(-1, -1, 1, 3),
    ).squeeze(2)
    target_normal_velocity = (target_velocity * selected_normal).sum(-1)
    output_normal_velocity = (output_velocity * selected_normal).sum(-1)
    normal_error = F.smooth_l1_loss(
        output_normal_velocity, target_normal_velocity,
        reduction="none", beta=0.005,
    )
    normal_velocity = (normal_error * frame_valid).sum() / frame_valid.sum().clamp_min(1)
    rebound = occurred & frame_valid & (target_normal_velocity > 0.005)
    rebound_velocity = (normal_error * rebound).sum() / rebound.sum().clamp_min(1)

    # Match the maximum post-contact displacement along the active support
    # normal.  This supervises rebound amplitude without deformation points.
    contact_index = occurred.to(torch.int64).argmax(1)
    batch_index = torch.arange(output.com.shape[0], device=output.com.device)
    contact_normal = selected_normal[batch_index, contact_index]
    target_relative = target_com - target_com[batch_index, contact_index][:, None]
    output_relative = output.com - output.com[batch_index, contact_index][:, None]
    target_height = (target_relative * contact_normal[:, None]).sum(-1).masked_fill(~occurred, -torch.inf).amax(1)
    output_height = (output_relative * contact_normal[:, None]).sum(-1).masked_fill(~occurred, -torch.inf).amax(1)
    has_contact = contact.any(1)
    # Avoid inf * 0 producing NaN for trajectories that never contact a plane.
    target_height = torch.where(has_contact, target_height, torch.zeros_like(target_height))
    output_height = torch.where(has_contact, output_height, torch.zeros_like(output_height))
    apex_error = F.smooth_l1_loss(
        output_height / radius, target_height / radius,
        reduction="none", beta=0.02,
    )
    rebound_apex = (apex_error * has_contact).sum() / has_contact.sum().clamp_min(1)

    target_speed = torch.linalg.vector_norm(target_velocity, dim=-1)
    rest_candidate = occurred & frame_valid & (target_speed <= 0.01)
    late_rest_mask = rest_candidate.clone()
    if late_rest_mask.shape[1] >= 3:
        late_rest_mask[:, :2] = False
        late_rest_mask[:, 2:] &= rest_candidate[:, 1:-1] & rest_candidate[:, :-2]
    rest_error = F.smooth_l1_loss(
        output_velocity, torch.zeros_like(output_velocity),
        reduction="none", beta=0.005,
    ).sum(-1)
    late_rest = (rest_error * late_rest_mask).sum() / late_rest_mask.sum().clamp_min(1)
    support = torch.relu(output.minimum_distance - contact_fraction).square()
    support_gap = (support * contact).sum() / contact.sum().clamp_min(1)
    penetration_value = torch.relu(-output.minimum_distance).square()
    penetration = (penetration_value * frame_valid).sum() / frame_valid.sum().clamp_min(1)
    pre = (~occurred) & frame_valid
    change = ((output.com - proposal_com) / radius[:, None, None]).square().sum(-1)
    pre_contact_change = (change * pre).sum() / pre.sum().clamp_min(1)
    total = (
        com + 2.0 * velocity + 2.0 * normal_velocity
        + 2.0 * rebound_velocity + rebound_apex + late_rest
        + 5.0 * support_gap + 10.0 * penetration
        + 0.25 * pre_contact_change
    )
    return SoftReboundLoss(
        total, com, velocity, normal_velocity, rebound_velocity,
        rebound_apex, late_rest, support_gap, penetration, pre_contact_change,
    )


@dataclass
class SoftSE3Loss:
    total: Tensor
    rebound: SoftReboundLoss
    rotation: Tensor
    angular_velocity: Tensor
    angular_path: Tensor
    under_rotation: Tensor
    pre_contact_angular_change: Tensor
    rotation_confidence: Tensor

    def metrics(self):
        values = {f"rebound_{name}": value for name, value in self.rebound.metrics().items()}
        values.update({
            name: value for name, value in self.__dict__.items()
            if name not in {"total", "rebound"}
        })
        return values


def soft_se3_contact_loss(
    output, target_position: Tensor, target_mask: Tensor, targets,
    proposal_com: Tensor, proposal_rotation: Tensor, radius: Tensor,
    observed_com: Tensor, boundary_point: Tensor, boundary_normal: Tensor,
    boundary_mask: Tensor, contact_fraction: float = 0.02,
) -> SoftSE3Loss:
    """Joint soft translation/rotation objective with deformation-aware SO(3)."""
    rebound = soft_rebound_loss(
        output, target_position, target_mask, proposal_com, radius, observed_com,
        boundary_point, boundary_normal, boundary_mask, contact_fraction,
    )
    frame_valid = target_mask.any(2)
    distance = point_plane_distance(target_position, boundary_point, boundary_normal)
    valid_boundary = target_mask[..., None] & boundary_mask[:, None, None]
    contact = distance.masked_fill(~valid_boundary, torch.inf).amin((2, 3)) <= contact_fraction * radius[:, None]
    occurred = contact.long().cumsum(1).gt(0)

    # Kabsch displacement is the non-rigid residual. Downweight orientation
    # targets when deformation makes a single object rotation ambiguous.
    residual = torch.linalg.vector_norm(targets.displacement, dim=-1) / radius[:, None, None]
    residual = (residual * target_mask).sum(2) / target_mask.sum(2).clamp_min(1)
    confidence = 1.0 / (1.0 + (residual / 0.15).square())
    rotation_weight = confidence * targets.valid_rotation * frame_valid * occurred
    rotation_error = rotation_chordal(output.rotation, targets.rotation)
    rotation = (rotation_error * rotation_weight).sum() / rotation_weight.sum().clamp_min(1e-6)

    def omega(value):
        relative = value[:, :-1].transpose(-1, -2) @ value[:, 1:]
        return rotation_matrix_to_vector(relative)

    predicted_omega, target_omega = omega(output.rotation), omega(targets.rotation)
    pair_weight = torch.minimum(confidence[:, 1:], confidence[:, :-1])
    pair_weight = pair_weight * targets.valid_rotation[:, 1:] * targets.valid_rotation[:, :-1] * occurred[:, 1:]
    omega_error = F.smooth_l1_loss(
        predicted_omega, target_omega, reduction="none", beta=0.01,
    ).sum(-1)
    angular_velocity = (omega_error * pair_weight).sum() / pair_weight.sum().clamp_min(1e-6)
    predicted_path = (torch.linalg.vector_norm(predicted_omega, dim=-1) * pair_weight).sum(1)
    target_path = (torch.linalg.vector_norm(target_omega, dim=-1) * pair_weight).sum(1)
    normalizer = pair_weight.sum(1).clamp_min(1)
    angular_path = F.smooth_l1_loss(
        predicted_path / normalizer, target_path / normalizer,
        reduction="mean", beta=0.01,
    )
    under_rotation = (torch.relu((target_path - predicted_path) / normalizer - 0.005).square()).mean()
    pre_contact = (~occurred) & frame_valid
    pre_change = rotation_chordal(output.rotation, proposal_rotation)
    pre_contact_angular_change = (pre_change * pre_contact).sum() / pre_contact.sum().clamp_min(1)
    total = (
        rebound.total + rotation + 2.0 * angular_velocity
        + angular_path + 2.0 * under_rotation
        + 0.25 * pre_contact_angular_change
    )
    return SoftSE3Loss(
        total, rebound, rotation, angular_velocity, angular_path,
        under_rotation, pre_contact_angular_change,
        (confidence * frame_valid).sum() / frame_valid.sum().clamp_min(1),
    )


@dataclass
class RoutedContactOutput:
    position: Tensor
    com: Tensor
    rotation: Tensor
    p_soft: Tensor
    route: Tensor
    global_output: object
    rigid_output: object
    soft_output: object


class MaterialRoutedLinearContact(nn.Module):
    """Frozen-global carrier routed between rigid and soft COM experts."""

    contract_version = "material_routed_linear_contact_mvp_v1"

    def __init__(self, physical, rigid_expert, soft_expert, gate,
                 rigid_threshold: float, soft_threshold: float,
                 feature_contract: str = "static_v2"):
        super().__init__()
        if not 0 <= rigid_threshold < soft_threshold <= 1:
            raise ValueError("material routing thresholds must satisfy 0 <= rigid < soft <= 1")
        self.physical = physical
        self.rigid_expert = rigid_expert
        self.soft_expert = soft_expert
        self.gate = gate
        self.rigid_threshold = float(rigid_threshold)
        self.soft_threshold = float(soft_threshold)
        self.feature_contract = feature_contract

    def forward(self, **inputs) -> RoutedContactOutput:
        global_output = self.physical(**inputs)
        shape, observed_com, radius = centered_reference(inputs["x1"], inputs["input_mask"])
        boundaries = (
            {key: inputs[key] for key in BOUNDARY_KEYS}
            if all(key in inputs for key in BOUNDARY_KEYS)
            else floor_as_boundary(inputs["floor_z"])
        )
        rigid = self.rigid_expert(
            global_output.com, global_output.rotation, shape,
            global_output.physical_hidden, inputs["input_mask"], radius,
            observed_com, **boundaries,
        )
        soft = self.soft_expert(
            global_output.com, global_output.rotation, shape,
            global_output.physical_hidden, inputs["input_mask"], radius,
            observed_com, **boundaries,
        )
        if self.feature_contract == "dino_only_v3":
            probability = self.gate(causal_dino_features(inputs)).sigmoid()
        else:
            feature_fn = legacy_material_features if self.feature_contract == "legacy_v1" else causal_material_features
            dino, geometry = feature_fn(inputs, global_output, shape, radius)
            probability = self.gate(dino, geometry).sigmoid()
        route = torch.where(
            probability <= self.rigid_threshold, torch.zeros_like(probability, dtype=torch.long),
            torch.where(
                probability >= self.soft_threshold,
                torch.ones_like(probability, dtype=torch.long),
                torch.full_like(probability, 2, dtype=torch.long),
            ),
        )
        global_position = reconstruct_positions(
            global_output.com, global_output.rotation, shape,
            torch.zeros_like(global_output.canonical_displacement),
        )
        def choose(global_value, rigid_value, soft_value):
            shape = (route.shape[0],) + (1,) * (global_value.ndim - 1)
            rigid_route = (route == 0).view(shape)
            soft_route = (route == 1).view(shape)
            return torch.where(
                rigid_route, rigid_value,
                torch.where(soft_route, soft_value, global_value),
            )
        com = choose(global_output.com, rigid.com, soft.com)
        position = choose(global_position, rigid.position, soft.position)
        rotation = global_output.rotation
        return RoutedContactOutput(
            position, com, rotation, probability, route,
            global_output, rigid, soft,
        )


def load_material_routed_contact(
    config, global_checkpoint, rigid_checkpoint, soft_checkpoint,
    gate_checkpoint, rigid_threshold: float, soft_threshold: float,
    device="cpu",
):
    """Load the immutable trunk/rigid expert and the two new MVP modules."""
    from .staging import freeze, module_sha256
    from .training import build_shared_modules, load_v5_stage
    from .unified_contact_corrector import UnifiedSE3ContactCorrectorV3

    device = torch.device(device)
    physical, _ = build_shared_modules(config, device)
    global_state = load_v5_stage(physical, global_checkpoint, "shared_global", device)
    rigid = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    rigid_state = load_v5_stage(
        rigid, rigid_checkpoint, "unified_se3_contact_v3_linear", device,
    )
    soft = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    soft_header = torch.load(soft_checkpoint, map_location="cpu", weights_only=False)
    soft_stage = soft_header.get("stage")
    if soft_stage not in {
        "soft_rebound_linear_expert_mvp_v1",
        "soft_rebound_angular_joint_expert_v2",
        "soft_rebound_angular_joint_expert_fresh_v2",
    }:
        raise ValueError("unsupported soft expert stage")
    soft_state = load_v5_stage(soft, soft_checkpoint, soft_stage, device)
    seeds = {int(s.get("seed", -1)) for s in (global_state, rigid_state, soft_state)}
    if len(seeds) != 1:
        raise ValueError("global, rigid and soft expert checkpoints must share one seed")
    physical_hash, rigid_hash = module_sha256(physical), module_sha256(rigid)
    if rigid_state.get("protected", {}).get("shared_physical") != physical_hash:
        raise ValueError("rigid expert does not protect the selected frozen trunk")
    protected = soft_state.get("protected", {})
    if protected.get("shared_physical") != physical_hash or protected.get("rigid_linear_expert") != rigid_hash:
        raise ValueError("soft expert does not protect the selected trunk and rigid expert")
    gate_state = torch.load(gate_checkpoint, map_location=device, weights_only=False)
    gate_contract = gate_state.get("contract")
    if gate_contract not in {
        CausalDinoGeometryGate.contract_version,
        "causal_dino_geometry_material_gate_v1",
        CausalDinoOnlyGate.contract_version,
    }:
        raise ValueError("unsupported material gate checkpoint")
    dimensions = gate_state["dimensions"]
    gate = (
        CausalDinoOnlyGate(dimensions["dino"]).to(device)
        if gate_contract == CausalDinoOnlyGate.contract_version
        else CausalDinoGeometryGate(dimensions["dino"], dimensions["geometry"]).to(device)
    )
    gate.load_state_dict(gate_state["model"], strict=True)
    routed = MaterialRoutedLinearContact(
        physical, rigid, soft, gate, rigid_threshold, soft_threshold,
        "dino_only_v3" if gate_contract == CausalDinoOnlyGate.contract_version
        else "legacy_v1" if gate_contract == "causal_dino_geometry_material_gate_v1"
        else "static_v2",
    ).to(device)
    freeze(routed); routed.eval()
    return routed, {
        "global": global_state, "rigid": rigid_state,
        "soft": soft_state, "gate": gate_state,
    }
