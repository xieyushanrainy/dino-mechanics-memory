import torch

from dino_mechanics_memory.floor_boundary_graph import floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.unified_contact_corrector import (
    UnifiedSE3ContactCorrectorV3,
)
from experiments.rigid_interaction_contact_pilot_v1.model import (
    RigidInteractionLinearCorrector,
)
from experiments.rigid_interaction_contact_pilot_v1.pilot import _batch


def _fixture(points=12, frames=5):
    torch.manual_seed(31)
    x1 = torch.randn(1, points, 3) * 0.1
    x1[..., 2] += 0.4
    mask = torch.ones(1, points, dtype=torch.bool)
    shape, observed, radius = centered_reference(x1, mask)
    proposal_com = observed[:, None].expand(-1, frames, -1).clone()
    proposal_com[..., 2] -= torch.linspace(0.05, 0.35, frames)
    rotation = torch.eye(3)[None, None].expand(1, frames, 3, 3).clone()
    hidden = torch.randn(1, frames, points, 8)
    floor_z = torch.zeros(1)
    boundaries = floor_as_boundary(floor_z)
    return (
        proposal_com, rotation, shape, hidden, mask, radius, observed,
        floor_z, boundaries,
    )


def test_pilot_batch_moves_tensors_to_requested_device():
    sample = {"tensor": torch.ones(3), "uid": "example"}
    batch = _batch(sample, torch.device("cpu"))
    assert batch["tensor"].shape == (1, 3)
    assert batch["tensor"].device.type == "cpu"
    assert batch["uid"] == ["example"]


def test_no_grad_cached_input_can_be_saved_for_candidate_backward():
    with torch.no_grad():
        cached = torch.randn(4, 3) * 2
    assert not torch.is_inference(cached)
    candidate = torch.nn.Linear(3, 1)
    candidate(cached).square().mean().backward()
    assert candidate.weight.grad is not None


def test_zero_initialized_interaction_matches_zero_initialized_v3_projection():
    values = _fixture()
    proposal_com, rotation, shape, hidden, mask, radius, observed, floor_z, b = values
    interaction = RigidInteractionLinearCorrector(
        physical_dim=8, interaction_dim=16, blocks=1,
        dropout=0, recurrent_dim=16,
    ).eval()
    v3 = UnifiedSE3ContactCorrectorV3(
        physical_dim=8, hidden_dim=16, boundary_top_k=1,
    ).eval()
    with torch.inference_mode():
        candidate = interaction(
            proposal_com, rotation, shape, hidden, mask, radius, observed,
            floor_z, b["boundary_point"], b["boundary_normal"],
            b["boundary_mask"], b["boundary_velocity"],
        )
        baseline = v3(
            proposal_com, rotation, shape, hidden, mask, radius, observed,
            **b,
        )
    assert torch.allclose(candidate.com, baseline.com, atol=1e-7)
    assert torch.allclose(candidate.position, baseline.position, atol=1e-7)


def test_interaction_linear_corrector_preserves_proposal_rotation_exactly():
    values = _fixture()
    proposal_com, rotation, shape, hidden, mask, radius, observed, floor_z, b = values
    model = RigidInteractionLinearCorrector(
        physical_dim=8, interaction_dim=16, blocks=1,
        dropout=0, recurrent_dim=16,
    )
    output = model(
        proposal_com, rotation, shape, hidden, mask, radius, observed,
        floor_z, b["boundary_point"], b["boundary_normal"],
        b["boundary_mask"], b["boundary_velocity"],
    )
    reconstructed = output.com[:, :, None] + torch.einsum(
        "bni,btij->btnj", shape, rotation,
    )
    assert torch.allclose(output.position, reconstructed, atol=1e-7)


def test_interaction_encoder_receives_gradients_after_nonzero_output_head():
    values = _fixture()
    proposal_com, rotation, shape, hidden, mask, radius, observed, floor_z, b = values
    model = RigidInteractionLinearCorrector(
        physical_dim=8, interaction_dim=16, blocks=1,
        dropout=0, recurrent_dim=16,
    )
    torch.nn.init.normal_(model.velocity_delta.weight, std=1e-3)
    output = model(
        proposal_com, rotation, shape, hidden, mask, radius, observed,
        floor_z, b["boundary_point"], b["boundary_normal"],
        b["boundary_mask"], b["boundary_velocity"],
    )
    output.com.square().mean().backward()
    assert model.interaction.input.weight.grad.abs().sum() > 0
