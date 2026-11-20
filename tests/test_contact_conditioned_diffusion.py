import torch

from experiments.contact_conditioned_diffusion_v1.core import ContextDenoiser, contact_labels
from experiments.contact_conditioned_diffusion_v1.train_pose import (
    apply_multi_plane_clearance,
    apply_single_plane_clearance,
)
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule
from experiments.mechanics_diffusion_v1.core import ContactBoundaryGraph, MechanicsDenoiser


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


def test_contact_boundary_graph_couples_contact_and_impulse():
    graph = ContactBoundaryGraph(physical_dim=8, message_dim=4, top_k=2)
    hidden = torch.randn(2, 3, 5, 8)
    position = torch.randn(2, 3, 5, 3)
    point = torch.zeros(2, 2, 3)
    normal = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]).expand(2, -1, -1)
    mask = torch.ones(2, 2, dtype=torch.bool)
    contact = torch.zeros(2, 3, 2)
    impulse = torch.zeros(2, 3, 2)
    output0, signed = graph(hidden, position, torch.ones(2), point, normal, mask,
                            contact, impulse)
    output1, _ = graph(hidden, position, torch.ones(2), point, normal, mask,
                       torch.ones_like(contact), torch.ones_like(impulse))
    assert output0.shape == (2, 3, 4)
    assert signed.shape == (2, 3, 5, 2)
    assert not torch.allclose(output0, output1)


def test_mechanics_denoiser_shapes_for_attention_and_gnn():
    batch, frames, points, planes, width = 2, 4, 7, 6, 32
    _, abar = cosine_schedule(5, torch.device("cpu"))
    source = TemporalDenoiser(6, 8, frames, width=width, blocks=2)
    geometry = {
        "prior_token": torch.zeros(batch, frames, 6),
        "observed_rotation": torch.eye(3).expand(batch, -1, -1),
        "observed_com": torch.zeros(batch, 3),
        "radius": torch.ones(batch),
        "reference": torch.randn(batch, points, 3) * 0.1,
        "boundary_point": torch.zeros(batch, planes, 3),
        "boundary_normal": torch.tensor([[
            [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0],
        ]]).expand(batch, -1, -1),
        "boundary_mask": torch.ones(batch, planes, dtype=torch.bool),
    }
    for mode in ("attention", "gnn"):
        model = MechanicsDenoiser(
            8, frames, abar, torch.zeros(1, 1, 18), torch.ones(1, 1, 18),
            width=width, blocks=2, refinement_blocks=1, geometry_mode=mode,
        )
        model.initialize_pose(source.state_dict(), train_pose_blocks=1)
        result = model(
            torch.randn(batch, frames, 18), torch.tensor([1, 2]), torch.randn(batch, 8),
            geometry, torch.zeros(batch, frames, planes, dtype=torch.bool),
        )
        assert result.shape == (batch, frames, 18)
