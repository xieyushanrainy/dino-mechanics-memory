"""Final v2 material router for the frozen causal rigid path.

Confident rigid objects use the frozen V3 linear contact corrector. Soft and
ambiguous objects preserve the frozen global proposal. There is intentionally
no learned soft or angular expert in this deployable module.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from .model import centered_reference, reconstruct_positions
from .rigidity_gate import masked_mean_std


DEDICATED_SOFT_ROOTS = {
    "v4_resimulation_runs_150_packaged",
    "v4_resimulation_runs_150_floor_only_packaged",
}


class CausalDinoOnlyGate(nn.Module):
    """Object-level material gate using observed DINO features only."""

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
    """Masked object-level mean/std; no geometry or trajectory information."""
    return masked_mean_std(
        batch["dino"], batch["input_mask"] & batch["dino_valid"], (1,),
    )


@dataclass
class RoutedContactOutput:
    position: Tensor
    com: Tensor
    rotation: Tensor
    reference_shape: Tensor
    physical_hidden: Tensor
    radius: Tensor
    p_soft: Tensor
    route: Tensor
    global_output: object
    rigid_output: object


class FinalMaterialRoutedRigidPath(nn.Module):
    """Frozen global path plus rigid-only V3 linear contact correction.

    Route IDs: 0=rigid expert, 1=soft pass-through, 2=uncertain pass-through.
    The upper threshold is retained for audit; both non-rigid routes have the
    same pose semantics.
    """

    contract_version = "material_routed_rigid_path_v2"

    def __init__(self, physical, rigid_expert, gate,
                 rigid_threshold: float, soft_threshold: float):
        super().__init__()
        if not 0 <= rigid_threshold < soft_threshold <= 1:
            raise ValueError("routing thresholds must satisfy 0 <= rigid < soft <= 1")
        self.physical = physical
        self.rigid_expert = rigid_expert
        self.gate = gate
        self.rigid_threshold = float(rigid_threshold)
        self.soft_threshold = float(soft_threshold)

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
        probability = self.gate(causal_dino_features(inputs)).sigmoid()
        route = torch.where(
            probability <= self.rigid_threshold,
            torch.zeros_like(probability, dtype=torch.long),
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
        rigid_route = route == 0
        return RoutedContactOutput(
            position=torch.where(rigid_route[:, None, None, None], rigid.position, global_position),
            com=torch.where(rigid_route[:, None, None], rigid.com, global_output.com),
            rotation=global_output.rotation,
            reference_shape=shape,
            physical_hidden=global_output.physical_hidden,
            radius=radius,
            p_soft=probability,
            route=route,
            global_output=global_output,
            rigid_output=rigid,
        )


def load_final_material_routed_path(
    config, global_checkpoint, rigid_checkpoint, gate_checkpoint,
    rigid_threshold: float, soft_threshold: float, device="cpu",
):
    """Load and validate all immutable dependencies of final architecture v2."""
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
    if int(global_state.get("seed", -1)) != int(rigid_state.get("seed", -2)):
        raise ValueError("global and rigid checkpoints must share a seed")
    physical_hash = module_sha256(physical)
    if rigid_state.get("protected", {}).get("shared_physical") != physical_hash:
        raise ValueError("rigid expert does not protect the selected frozen trunk")

    gate_state = torch.load(gate_checkpoint, map_location=device, weights_only=False)
    if gate_state.get("contract") != CausalDinoOnlyGate.contract_version:
        raise ValueError("final v2 requires the DINO-only v3 material gate")
    gate = CausalDinoOnlyGate(gate_state["dimensions"]["dino"]).to(device)
    gate.load_state_dict(gate_state["model"], strict=True)
    routed = FinalMaterialRoutedRigidPath(
        physical, rigid, gate, rigid_threshold, soft_threshold,
    ).to(device)
    freeze(routed)
    routed.eval()
    return routed, {"global": global_state, "rigid": rigid_state, "gate": gate_state}
