from types import SimpleNamespace

import torch
from torch import nn

from dino_mechanics_memory.material_routed_contact import (
    CausalDinoOnlyGate, FinalMaterialRoutedRigidPath, causal_dino_features,
)
from train_dino_material_gate_v3 import conservative_abstention_thresholds, rollout_identity


class ConstantGate(nn.Module):
    def __init__(self, probabilities):
        super().__init__()
        self.register_buffer("logits", torch.logit(torch.tensor(probabilities)))

    def forward(self, features):
        return self.logits[:features.shape[0]]


class DummyPhysical(nn.Module):
    def forward(self, **inputs):
        batch, points = inputs["x1"].shape[:2]
        frames = 2
        com = torch.zeros(batch, frames, 3)
        return SimpleNamespace(
            com=com,
            rotation=torch.eye(3).view(1, 1, 3, 3).expand(batch, frames, -1, -1),
            physical_hidden=torch.zeros(batch, frames, points, 4),
            canonical_displacement=torch.zeros(batch, frames, points, 3),
        )


class DummyRigid(nn.Module):
    def forward(self, proposal_com, proposal_rotation, reference_shape, *args, **kwargs):
        com = proposal_com + 1
        position = com[:, :, None] + torch.einsum("bni,btij->btnj", reference_shape, proposal_rotation)
        return SimpleNamespace(com=com, rotation=proposal_rotation, position=position)


def test_dino_only_gate_has_no_geometry_parameters_or_argument():
    gate = CausalDinoOnlyGate(8)
    assert gate(torch.randn(4, 8)).shape == (4,)
    assert all("geometry" not in name for name, _ in gate.named_parameters())
    assert gate.contract_version == "causal_dino_only_material_gate_v3"


def test_dino_features_are_static_and_masked():
    batch = {
        "input_mask": torch.tensor([[True, False]]),
        "dino_valid": torch.tensor([[True, True]]),
        "dino": torch.tensor([[[2.0, 4.0], [100.0, 200.0]]]),
    }
    feature = causal_dino_features(batch)
    assert feature.shape == (1, 4)
    assert torch.equal(feature[0, :2], torch.tensor([2.0, 4.0]))


def test_final_router_uses_rigid_only_below_low_threshold():
    model = FinalMaterialRoutedRigidPath(
        DummyPhysical(), DummyRigid(), ConstantGate([0.1, 0.9, 0.5]), 0.2, 0.8,
    )
    batch = 3
    result = model(
        x1=torch.zeros(batch, 1, 3), input_mask=torch.ones(batch, 1, dtype=torch.bool),
        dino=torch.zeros(batch, 1, 2), dino_valid=torch.ones(batch, 1, dtype=torch.bool),
        floor_z=torch.zeros(batch),
    )
    assert result.route.tolist() == [0, 1, 2]
    assert torch.all(result.com[0] == 1)
    assert torch.all(result.com[1:] == 0)
    assert result.rotation.data_ptr() == result.global_output.rotation.data_ptr()
    assert not hasattr(result, "soft_output")


def test_conservative_calibration_abstains_on_ambiguous_rigid_probability():
    probability = torch.tensor([0.01, 0.02, 0.75, 0.80, 0.90, 0.95])
    target = torch.tensor([0, 0, 0, 1, 1, 1])
    low, high, rigid_to_soft, soft_to_rigid, coverage = conservative_abstention_thresholds(
        probability, target,
    )
    assert high > 0.75 and low < 0.75
    assert rigid_to_soft == 0 and soft_to_rigid == 0
    assert coverage < 1


def test_gate_cache_uses_public_episode_identity_contract():
    assert rollout_identity({"episode_id": "uid__box__impulse_7"}) == "impulse_7"
