import copy
import json

import pytest
import torch
from torch import nn

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.losses import (
    deformation_amplitude_direction_loss,
    event_normalized_deformation_mse, event_stabilized_deformation_mse,
)
from dino_mechanics_memory.provenance import validate_inference_keys, validate_split_manifest
from dino_mechanics_memory.trajectory_dataset import MODEL_INPUT_KEYS
from dino_mechanics_memory.staging import (
    assert_unchanged,
    choose_rotation,
    deformation_promotion,
    freeze,
    snapshot,
)


def test_default_config_and_checkpoint_rejection():
    config = V5Config()
    config.validate()
    with pytest.raises(ValueError, match="random weights"):
        config.reject_checkpoint("v42/best.pt")


def test_removed_memory_fields_are_accepted_only_for_checkpoint_compatibility():
    historical = V5Config().to_dict()
    historical["memory"].update({"residual_bound": .05, "gate_logit": -4.0})
    historical["training"]["split_sha256"] = historical["training"].pop(
        "split_content_sha256",
    )
    loaded = V5Config.from_dict(historical)
    emitted = loaded.to_dict()
    assert "residual_bound" not in emitted["memory"]
    assert "gate_logit" not in emitted["memory"]
    assert "split_sha256" not in emitted["training"]

    for path in (
        "config/generic_boundary_default.json",
        "config/generic_boundary_memory.json",
    ):
        current = json.loads(open(path).read())
        assert "residual_bound" not in current["memory"]
        assert "gate_logit" not in current["memory"]


def test_inference_key_contract_rejects_labels_and_family():
    validate_inference_keys(MODEL_INPUT_KEYS)
    assert "dino" in MODEL_INPUT_KEYS and "neighbour_indices" in MODEL_INPUT_KEYS
    with pytest.raises(ValueError, match="forbidden"):
        validate_inference_keys({"x0", "target"})
    with pytest.raises(ValueError, match="forbidden"):
        validate_inference_keys({"x0", "family"})
    with pytest.raises(ValueError, match="undeclared"):
        validate_inference_keys({"x0", "unreviewed_sensor"})


def test_split_validation_checks_hash_counts_and_disjointness():
    groups = {
        "train": {"uids": [f"a{i}" for i in range(40)]},
        "validation": {"uids": [f"b{i}" for i in range(10)]},
        "test": {"uids": [f"c{i}" for i in range(10)]},
    }
    manifest = {"manifest_content_sha256": "ok", "splits": groups}
    validate_split_manifest(manifest, "ok")
    leaked = copy.deepcopy(manifest)
    leaked["splits"]["test"]["uids"][0] = "a0"
    with pytest.raises(ValueError, match="leakage"):
        validate_split_manifest(leaked, "ok")


def test_zero_prediction_is_one_under_event_normalization():
    target = torch.randn(2, 3, 5, 3)
    predicted = torch.zeros_like(target)
    mask = torch.ones(2, 3, 5, dtype=torch.bool)
    stages = torch.tensor([[2, 3, 4], [2, 3, 4]])
    value = event_normalized_deformation_mse(
        predicted, target, mask, torch.ones(2, 3, dtype=torch.bool), stages,
        torch.ones(2),
    )
    assert torch.allclose(value, torch.tensor(1.0), atol=1e-6)


def test_stabilized_loss_bounds_rigid_zero_energy_gradient_scale():
    target = torch.zeros(1, 1, 4, 3)
    predicted = torch.zeros_like(target)
    predicted[..., 0] = 0.001
    mask = torch.ones(1, 1, 4, dtype=torch.bool)
    value = event_stabilized_deformation_mse(
        predicted, target, mask, torch.ones(1, 1, dtype=torch.bool),
        torch.tensor([[2]]), torch.ones(1), radius_floor_fraction=0.01,
    )
    assert torch.allclose(value, torch.tensor(0.01), atol=1e-6)


def test_soft_shape_loss_rewards_correct_amplitude_and_direction():
    target = torch.randn(1, 3, 5, 3)
    mask = torch.ones(1, 3, 5, dtype=torch.bool)
    valid_rotation = torch.ones(1, 3, dtype=torch.bool)
    stages = torch.tensor([[2, 3, 4]])
    radius = torch.ones(1)
    exact = deformation_amplitude_direction_loss(
        target, target, mask, valid_rotation, stages, radius,
    )
    zero_prediction = torch.zeros_like(target, requires_grad=True)
    zero = deformation_amplitude_direction_loss(
        zero_prediction, target, mask, valid_rotation, stages, radius,
    )
    opposite = deformation_amplitude_direction_loss(
        -target, target, mask, valid_rotation, stages, radius,
    )
    assert exact.amplitude < 1e-6
    assert exact.direction < 1e-6
    assert exact.amplitude_fraction == pytest.approx(1.0, abs=1e-6)
    assert zero.amplitude > exact.amplitude
    assert opposite.direction > zero.direction
    zero.direction.backward()
    assert torch.isfinite(zero_prediction.grad).all()
    assert torch.count_nonzero(zero_prediction.grad) > 0


def test_promotion_thresholds_and_rotation_fallback_are_global():
    base = deformation_promotion({42: .8, 123: .9, 456: .9})
    assert base.qualified and not base.success and base.use_memory
    success = deformation_promotion({42: .6, 123: .7, 456: .8})
    assert success.success and not success.use_memory
    assert choose_rotation(
        {42: 2., 123: 3., 456: 2.}, {42: 2.5, 123: 2.5, 456: 2.5},
    ) == "learned"
    assert choose_rotation(
        {42: 2., 123: 4., 456: 2.}, {42: 2.5, 123: 2.5, 456: 2.5},
    ) == "identity"


def test_frozen_stage_hash_detects_mutation():
    module = nn.Linear(3, 3)
    freeze(module)
    expected = snapshot((("com", module),))
    assert not any(parameter.requires_grad for parameter in module.parameters())
    assert_unchanged((("com", module),), expected)
    with torch.no_grad():
        module.weight.add_(1)
    with pytest.raises(RuntimeError, match="com"):
        assert_unchanged((("com", module),), expected)
