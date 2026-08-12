import torch

from dino_mechanics_memory.canonical_geometry import CanonicalTargets
from dino_mechanics_memory.floor_losses import floor_consistency_loss


def _targets(com, reference):
    batch, frames = com.shape[:2]
    rotation = torch.eye(3).expand(batch, frames, 3, 3).clone()
    return CanonicalTargets(
        com=com, rotation=rotation,
        displacement=torch.zeros(batch, frames, reference.shape[1], 3),
        valid_rotation=torch.ones(batch, frames, dtype=torch.bool),
        singular_values=torch.ones(batch, frames, 3),
        reference_shape=reference,
        radius=torch.ones(batch),
    )


def test_floor_loss_is_zero_for_matching_nonpenetrating_motion():
    reference = torch.tensor([[[-1.0, 0.0, -0.5], [1.0, 0.0, -0.5],
                               [0.0, 1.0, 0.5], [0.0, -1.0, 0.5]]])
    com = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 0.6]]])
    targets = _targets(com, reference)
    mask = torch.ones(1, 2, 4, dtype=torch.bool)
    loss = floor_consistency_loss(
        com, targets.rotation, targets, mask, torch.zeros(1),
    )
    assert torch.allclose(loss.total, torch.zeros(()), atol=1e-7)


def test_floor_loss_penalizes_penetration_and_backpropagates_to_com():
    reference = torch.tensor([[[-1.0, 0.0, -0.5], [1.0, 0.0, -0.5],
                               [0.0, 1.0, 0.5], [0.0, -1.0, 0.5]]])
    target_com = torch.tensor([[[0.0, 0.0, 0.6], [0.0, 0.0, 0.6]]])
    predicted_com = torch.tensor(
        [[[0.0, 0.0, 0.2], [0.0, 0.0, 0.2]]], requires_grad=True,
    )
    targets = _targets(target_com, reference)
    mask = torch.ones(1, 2, 4, dtype=torch.bool)
    loss = floor_consistency_loss(
        predicted_com, targets.rotation, targets, mask, torch.zeros(1),
    )
    assert loss.penetration > 0
    loss.total.backward()
    assert predicted_com.grad is not None
    assert predicted_com.grad[..., 2].abs().sum() > 0
