from types import SimpleNamespace

import torch

from dino_mechanics_memory.canonical_geometry import CanonicalTargets
from dino_mechanics_memory.physical_losses import compute_v42_global_losses


def fixture(angle: float):
    cosine, sine = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
    rotation = torch.tensor([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])
    predicted = rotation[None, None].expand(1, 2, 3, 3).clone()
    identity = torch.eye(3)[None, None].expand_as(predicted).clone()
    reference_shape = torch.tensor([[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]])
    targets = CanonicalTargets(
        com=torch.zeros(1, 2, 3), rotation=identity,
        displacement=torch.zeros(1, 2, 4, 3),
        valid_rotation=torch.ones(1, 2, dtype=torch.bool),
        singular_values=torch.ones(1, 2, 3),
        reference_shape=reference_shape, radius=torch.ones(1),
    )
    output = SimpleNamespace(com=torch.zeros(1, 2, 3), rotation=predicted)
    batch = {
        "target_mask": torch.ones(1, 2, 4, dtype=torch.bool),
        "family": ["soft_body"],
    }
    return output, batch, targets


def test_rotation_uses_pi_normalized_geodesic_angle():
    output, batch, targets = fixture(torch.pi / 2)
    losses = compute_v42_global_losses(
        output, batch, targets, com_weight=1.0, rotation_weight=1.0,
    )
    assert torch.isclose(losses.rotation, torch.tensor(0.5), atol=1e-5)
    assert torch.isclose(losses.rotation_total, torch.tensor(0.625), atol=1e-5)


def test_global_task_weights_balance_com_and_rotation_groups():
    output, batch, targets = fixture(torch.pi / 2)
    losses = compute_v42_global_losses(
        output, batch, targets, com_weight=3.0, rotation_weight=2.0,
    )
    expected = 3.0 * losses.com_total + 2.0 * losses.rotation_total
    assert torch.isclose(losses.total, expected)


def test_global_task_weights_must_be_positive():
    output, batch, targets = fixture(torch.pi / 2)
    try:
        compute_v42_global_losses(output, batch, targets, rotation_weight=0)
    except ValueError as error:
        assert "must be positive" in str(error)
    else:
        raise AssertionError("zero rotation weight must be rejected")
