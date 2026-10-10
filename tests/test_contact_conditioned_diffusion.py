import torch

from experiments.contact_conditioned_diffusion_v1.core import ContextDenoiser, contact_labels
from experiments.contact_conditioned_diffusion_v1.train_pose import (
    apply_multi_plane_clearance,
    apply_single_plane_clearance,
)


def test_contact_labels_choose_closest_plane():
    batch = {
        "com": torch.tensor([[[0.0, 0.015, 0.0], [0.0, 0.1, 0.0]]]),
        "rotation": torch.eye(3).reshape(1, 1, 3, 3).expand(1, 2, -1, -1),
        "physics_reference": torch.zeros(1, 1, 3),
        "physics_boundary_point": torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]),
        "physics_boundary_normal": torch.tensor([[[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]]),
        "physics_boundary_mask": torch.tensor([[True, True]]),
        "radius": torch.ones(1),
        "valid": torch.ones(1, 2, dtype=torch.bool),
    }
    assert contact_labels(batch).tolist() == [[1, 0]]


def test_context_denoiser_shapes_with_attention_and_contact():
    model = ContextDenoiser(6, 8, 5, width=32, blocks=2,
                            contact_channels=7, use_boundary_attention=True)
    output = model(
        torch.randn(3, 5, 6), torch.tensor([1, 2, 3]), torch.randn(3, 8),
        torch.randn(3, 2, 7), torch.ones(3, 2, dtype=torch.bool),
        torch.randn(3, 5, 7),
    )
    assert output.shape == (3, 5, 6)


def test_single_plane_clearance_sets_requested_gap():
    batch = {
        "physics_reference": torch.zeros(1, 1, 3),
        "physics_boundary_point": torch.zeros(1, 1, 3),
        "physics_boundary_normal": torch.tensor([[[0.0, 1.0, 0.0]]]),
        "physics_boundary_mask": torch.tensor([[True]]),
        "radius": torch.ones(1),
    }
    com = torch.tensor([[[[0.0, -0.3, 0.0]]]])
    rotation = torch.eye(3).reshape(1, 1, 1, 3, 3)
    corrected = apply_single_plane_clearance(
        com, rotation, torch.tensor([[[0.01]]]), torch.tensor([[[1]]]), batch
    )
    assert torch.allclose(corrected[..., 1], torch.tensor([[[0.01]]]), atol=1e-6)


def test_multi_plane_clearance_satisfies_corner():
    batch = {
        "physics_reference": torch.zeros(1, 1, 3),
        "physics_boundary_point": torch.zeros(1, 2, 3),
        "physics_boundary_normal": torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]),
        "physics_boundary_mask": torch.tensor([[True, True]]),
        "radius": torch.ones(1),
    }
    com = torch.tensor([[[[-0.3, -0.2, 1.0]]]])
    rotation = torch.eye(3).reshape(1, 1, 1, 3, 3)
    corrected = apply_multi_plane_clearance(
        com, rotation, torch.tensor([[[[0.01, 0.02]]]]),
        torch.tensor([[[True, True]]]), batch,
    )
    assert torch.allclose(corrected[..., :2], torch.tensor([[[[0.01, 0.02]]]]), atol=1e-6)
