import torch

from dino_mechanics_memory.material_routed_contact import (
    CausalDinoGeometryGate, soft_rebound_loss,
)
from dino_mechanics_memory.unified_contact_corrector import UnifiedContactOutput


def output(com, minimum_distance):
    batch, frames, _ = com.shape
    return UnifiedContactOutput(
        com=com,
        rotation=torch.eye(3).view(1, 1, 3, 3).expand(batch, frames, -1, -1),
        position=com[:, :, None],
        contact_strength=torch.zeros(batch, frames),
        minimum_distance=minimum_distance,
        velocity_correction=torch.zeros(batch, frames, 3),
        angular_correction=torch.zeros(batch, frames, 3),
    )


def test_causal_gate_uses_only_declared_feature_vectors():
    gate = CausalDinoGeometryGate(8, 11)
    logits = gate(torch.randn(4, 8), torch.randn(4, 11))
    assert logits.shape == (4,)
    assert gate.contract_version == "causal_dino_geometry_material_gate_v1"


def test_soft_rebound_loss_is_finite_without_contact():
    com = torch.zeros(1, 5, 3)
    target = com[:, :, None].clone()
    loss = soft_rebound_loss(
        output(com, torch.ones(1, 5)), target, torch.ones(1, 5, 1, dtype=torch.bool),
        com, torch.ones(1), torch.zeros(1, 3),
        torch.tensor([[[0.0, 0.0, -10.0]]]), torch.tensor([[[0.0, 0.0, 1.0]]]),
        torch.ones(1, 1, dtype=torch.bool),
    )
    assert torch.isfinite(loss.total)
    assert loss.rebound_apex == 0


def test_soft_rebound_objective_prefers_preserved_bounce():
    z = torch.tensor([1.0, 0.2, 0.0, 0.4, 0.2])
    target_com = torch.zeros(1, 5, 3); target_com[0, :, 2] = z
    target = target_com[:, :, None]
    damped = target_com.clone(); damped[0, 3:, 2] = 0
    common = (
        target, torch.ones(1, 5, 1, dtype=torch.bool), target_com,
        torch.ones(1), target_com[:, 0], torch.zeros(1, 1, 3),
        torch.tensor([[[0.0, 0.0, 1.0]]]), torch.ones(1, 1, dtype=torch.bool),
    )
    preserved_loss = soft_rebound_loss(output(target_com, z[None]), *common).total
    damped_loss = soft_rebound_loss(output(damped, damped[..., 2]), *common).total
    assert preserved_loss < damped_loss
