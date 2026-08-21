from types import SimpleNamespace

import torch
import pytest
from torch import nn

from dino_mechanics_memory.contact_corrector import (
    GaussianAngularContactCorrector, GaussianContactRigidCorrector,
)
from dino_mechanics_memory.floor_boundary_graph import floor_as_boundary
from dino_mechanics_memory.rigid_path import SelectedRigidPath, UnifiedSelectedRigidPath
from dino_mechanics_memory.staging import module_sha256
from dino_mechanics_memory.training import validate_selected_rigid_states
from dino_mechanics_memory.unified_contact_corrector import UnifiedSE3ContactCorrector


class ProposalPhysical(nn.Module):
    def __init__(self, proposal_com, frames, hidden_dim):
        super().__init__()
        self.register_buffer("proposal_com", proposal_com)
        self.frames = frames
        self.hidden_dim = hidden_dim

    def forward(self, **inputs):
        batch, points = inputs["x1"].shape[:2]
        rotation = torch.eye(3, device=inputs["x1"].device)[None, None].expand(
            batch, self.frames, -1, -1,
        )
        shape = inputs["x1"] - inputs["x1"].mean(1, keepdim=True)
        position = self.proposal_com[:, :, None] + torch.einsum(
            "bni,btij->btnj", shape, rotation,
        )
        return SimpleNamespace(
            com=self.proposal_com,
            rotation=rotation,
            position=position,
            physical_hidden=inputs["x1"].new_zeros(
                batch, self.frames, points, self.hidden_dim,
            ),
        )


def inputs(frames=5, points=6):
    torch.manual_seed(7)
    x1 = torch.randn(1, points, 3) * 0.05
    x1[..., 2] += 0.08
    values = {
        "x0": x1.clone(),
        "x1": x1,
        "input_mask": torch.ones(1, points, dtype=torch.bool),
        "floor_z": torch.zeros(1),
    }
    return {**values, **floor_as_boundary(values["floor_z"])}


def build_path(proposal_com, frames=5, hidden_dim=8):
    return SelectedRigidPath(
        ProposalPhysical(proposal_com, frames, hidden_dim),
        GaussianContactRigidCorrector(hidden_dim, hidden_dim=16),
        GaussianAngularContactCorrector(hidden_dim, hidden_dim=16),
    ).eval()


def test_selected_rigid_path_returns_angular_reconstruction():
    proposal = torch.tensor([[[0.0, 0.0, 0.08 - 0.03 * frame] for frame in range(5)]])
    path = build_path(proposal)
    with torch.inference_mode():
        output = path(**inputs())
    assert torch.equal(output.position, output.angular_output.position)
    assert torch.equal(output.com, output.angular_output.com)
    assert torch.equal(output.rotation, output.angular_output.rotation)
    assert output.position.shape == (1, 5, 6, 3)


def test_unified_selected_rigid_path_replaces_both_legacy_correctors():
    proposal = torch.tensor([[[0.0, 0.0, 0.08 - 0.03 * frame] for frame in range(5)]])
    path = UnifiedSelectedRigidPath(
        ProposalPhysical(proposal, 5, 8),
        UnifiedSE3ContactCorrector(8, hidden_dim=16, boundary_top_k=3),
    ).eval()
    with torch.inference_mode():
        output = path(**inputs())
    assert torch.equal(output.position, output.unified_output.position)
    assert torch.equal(output.com, output.unified_output.com)
    assert torch.equal(output.rotation, output.unified_output.rotation)
    assert output.position.shape == (1, 5, 6, 3)


def test_corrected_rigid_prefix_is_independent_of_later_proposals():
    proposal = torch.tensor([[[0.0, 0.0, 0.08 - 0.01 * frame] for frame in range(5)]])
    changed = proposal.clone()
    changed[:, 3:] += torch.tensor([0.4, -0.2, 0.3])
    first = build_path(proposal)
    second = build_path(changed)
    second.linear.load_state_dict(first.linear.state_dict())
    second.angular.load_state_dict(first.angular.state_dict())
    with torch.inference_mode():
        a = first(**inputs())
        b = second(**inputs())
    assert torch.allclose(a.position[:, :3], b.position[:, :3], atol=1e-7)
    assert torch.allclose(a.rotation[:, :3], b.rotation[:, :3], atol=1e-7)


def test_selected_rigid_checkpoint_chain_requires_matching_seed_and_hashes():
    physical = nn.Linear(3, 3)
    linear = nn.Linear(3, 3)
    physical_hash = module_sha256(physical)
    linear_hash = module_sha256(linear)
    global_state = {"seed": 42}
    linear_state = {
        "seed": 42, "protected": {"shared_physical": physical_hash},
    }
    angular_state = {
        "seed": 42,
        "protected": {
            "shared_physical": physical_hash,
            "linear_corrector": linear_hash,
        },
    }
    validate_selected_rigid_states(
        physical, linear, global_state, linear_state, angular_state,
    )

    mismatched_seed = {**angular_state, "seed": 123}
    with pytest.raises(ValueError, match="matching seed"):
        validate_selected_rigid_states(
            physical, linear, global_state, linear_state, mismatched_seed,
        )

    wrong_hash = {
        **angular_state,
        "protected": {**angular_state["protected"], "linear_corrector": "bad"},
    }
    with pytest.raises(ValueError, match="selected linear"):
        validate_selected_rigid_states(
            physical, linear, global_state, linear_state, wrong_hash,
        )
