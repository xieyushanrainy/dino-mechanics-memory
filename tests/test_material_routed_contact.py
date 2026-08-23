import torch
from types import SimpleNamespace

from dino_mechanics_memory.material_routed_contact import (
    CausalDinoGeometryGate, CausalDinoOnlyGate, causal_dino_features,
    causal_material_features, soft_rebound_loss,
    soft_se3_contact_loss,
)
from dino_mechanics_memory.unified_contact_corrector import UnifiedContactOutput
from train_causal_material_gate_mvp import conservative_abstention_thresholds, rollout_identity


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


def rotating_output(rotation):
    frames = rotation.shape[1]
    com = torch.zeros(1, frames, 3)
    return UnifiedContactOutput(
        com, rotation, com[:, :, None], torch.zeros(1, frames),
        torch.zeros(1, frames), torch.zeros(1, frames, 3),
        torch.zeros(1, frames, 3),
    )


def test_causal_gate_uses_only_declared_feature_vectors():
    gate = CausalDinoGeometryGate(8, 11)
    logits = gate(torch.randn(4, 8), torch.randn(4, 11))
    assert logits.shape == (4,)
    assert gate.contract_version == "causal_dino_static_geometry_material_gate_v2"


def test_dino_only_gate_has_no_geometry_parameters_or_argument():
    gate = CausalDinoOnlyGate(8)
    assert gate(torch.randn(4, 8)).shape == (4,)
    assert all("geometry" not in name for name, _ in gate.named_parameters())
    assert gate.contract_version == "causal_dino_only_material_gate_v3"


def test_material_features_do_not_depend_on_physical_hidden():
    batch = {
        "input_mask": torch.tensor([[True, True]]),
        "dino_valid": torch.tensor([[True, True]]),
        "dino": torch.randn(1, 2, 4),
    }
    shape = torch.tensor([[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    dino, geometry = causal_material_features(batch, object(), shape, torch.ones(1))
    assert dino.shape == (1, 8)
    assert geometry.shape == (1, 7)
    assert torch.equal(dino, causal_dino_features(batch))


def test_conservative_calibration_abstains_on_ambiguous_rigid_probability():
    probability = torch.tensor([0.01, 0.02, 0.75, 0.80, 0.90, 0.95])
    target = torch.tensor([0, 0, 0, 1, 1, 1])
    low, high, rigid_to_soft, soft_to_rigid, coverage = conservative_abstention_thresholds(
        probability, target,
    )
    assert high > 0.75
    assert low < 0.75
    assert rigid_to_soft == 0
    assert soft_to_rigid == 0
    assert coverage < 1


def test_gate_cache_uses_public_episode_identity_contract():
    assert rollout_identity({"episode_id": "uid__box__impulse_7"}) == "impulse_7"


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


def test_joint_soft_loss_penalizes_missing_angular_path():
    angle = torch.tensor([0.0, 0.2, 0.4, 0.6])
    c, s = angle.cos(), angle.sin()
    target_rotation = torch.zeros(1, 4, 3, 3)
    target_rotation[0, :, 0, 0] = c; target_rotation[0, :, 0, 1] = -s
    target_rotation[0, :, 1, 0] = s; target_rotation[0, :, 1, 1] = c
    target_rotation[0, :, 2, 2] = 1
    identity = torch.eye(3).view(1, 1, 3, 3).expand(1, 4, -1, -1).clone()
    targets = SimpleNamespace(
        rotation=target_rotation, valid_rotation=torch.ones(1, 4, dtype=torch.bool),
        displacement=torch.zeros(1, 4, 1, 3),
    )
    target_position = torch.zeros(1, 4, 1, 3)
    args = (
        target_position, torch.ones(1, 4, 1, dtype=torch.bool), targets,
        torch.zeros(1, 4, 3), identity, torch.ones(1), torch.zeros(1, 3),
        torch.zeros(1, 1, 3), torch.tensor([[[0.0, 0.0, 1.0]]]),
        torch.ones(1, 1, dtype=torch.bool),
    )
    matched = soft_se3_contact_loss(rotating_output(target_rotation), *args)
    missing = soft_se3_contact_loss(rotating_output(identity), *args)
    assert matched.angular_path < missing.angular_path
    assert matched.angular_velocity < missing.angular_velocity
    assert missing.under_rotation > 0
