import torch

from dino_mechanics_memory.canonical_geometry import rotation_vector_to_matrix
from dino_mechanics_memory.rotation_kabsch import (
    PointwiseKabschRotation, weighted_kabsch,
)


def test_weighted_kabsch_recovers_known_row_vector_rotation():
    source = torch.tensor([[
        [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        [0.0, -2.0, 0.0], [0.0, 2.0, 0.0],
        [0.0, 0.0, 0.5],
    ]])[:, None]
    target = rotation_vector_to_matrix(torch.tensor([[[0.2, -0.3, 0.4]]]))
    destination = torch.einsum("btni,btij->btnj", source, target)
    predicted = weighted_kabsch(source, destination, torch.ones(1, 1, 5))
    assert torch.allclose(predicted, target, atol=1e-5)


def test_adapter_initializes_to_identity_and_keeps_valid_so3():
    adapter = PointwiseKabschRotation(physical_dim=8, hidden_dim=16)
    physical = torch.randn(1, 3, 5, 8)
    reference = torch.randn(1, 5, 3)
    reference -= reference.mean(1, keepdim=True)
    rotation, _, confidence = adapter(
        physical, reference, torch.randn(1, 5, 3),
        torch.ones(1, 3, 5), torch.ones(1, 5, dtype=torch.bool),
        torch.ones(1),
    )
    identity = torch.eye(3).expand_as(rotation)
    assert torch.allclose(rotation, identity, atol=1e-5)
    assert torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=1e-5)
    assert torch.all(torch.linalg.det(rotation) > 0.999)
    assert torch.allclose(confidence, torch.full_like(confidence, 0.5))
