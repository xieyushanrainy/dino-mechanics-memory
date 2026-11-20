import torch

from dino_mechanics_memory.canonical_geometry import (
    canonical_targets,
    rotation_vector_to_matrix,
)
from dino_mechanics_memory.model import centered_reference
from experiments.rotation_rigid_prior_twopass_v1.losses import (
    two_pass_physical_loss,
)
from experiments.rotation_rigid_prior_twopass_v1.model import (
    RigidPriorTwoPassPhysicalModel,
)


def _inputs(batch=1, points=16, frames=7):
    torch.manual_seed(14)
    x0 = torch.randn(batch, points, 3) * 0.1
    x0[..., 2] += 1
    angle = torch.full((batch,), 0.15)
    vector = torch.stack((torch.zeros_like(angle), torch.zeros_like(angle), angle), -1)
    step_rotation = rotation_vector_to_matrix(vector)
    centre = x0.mean(1)
    x1 = centre[:, None] + torch.einsum(
        "bni,bij->bnj", x0 - centre[:, None], step_rotation,
    )
    x1[..., 2] -= 0.01
    mask = torch.ones(batch, points, dtype=torch.bool)
    mask[:, -2:] = False
    indices = torch.stack((
        (torch.arange(points) - 1) % points,
        (torch.arange(points) + 1) % points,
    ), -1)[None].expand(batch, -1, -1)
    neighbours = torch.gather(
        x1[:, None].expand(-1, points, -1, -1), 2,
        indices[..., None].expand(-1, -1, -1, 3),
    )
    rest_vectors = neighbours - x1[:, :, None]
    return {
        "x0": x0,
        "x1": x1,
        "input_mask": mask,
        "dt": torch.full((batch,), 1 / 30),
        "gravity": torch.tensor([[0.0, 0.0, -9.81]]).expand(batch, -1),
        "floor_z": torch.zeros(batch),
        "reference": x1.clone(),
        "dino": torch.zeros(batch, points, 384),
        "dino_valid": mask.clone(),
        "neighbour_indices": indices,
        "neighbour_mask": mask[:, :, None].expand(-1, -1, 2).clone(),
        "rest_edge_vectors": rest_vectors,
        "rest_edge_lengths": torch.linalg.vector_norm(rest_vectors, dim=-1),
    }


def _model(frames=7):
    return RigidPriorTwoPassPhysicalModel(
        hidden_dim=16,
        frames=frames,
        dropout=0,
        blocks=1,
        heads=4,
        boundary_message_dim=8,
        boundary_top_k=3,
        gradient_checkpointing=False,
    )


def test_rigid_prior_preserves_reference_pairwise_distances_at_every_horizon():
    values = _inputs()
    output = _model().eval()(**values)
    shape, _, _ = centered_reference(values["x1"], values["input_mask"])
    source_distance = torch.cdist(shape, shape)
    prior_shape = output.rigid_prior_position - output.rigid_prior_position.mean(
        2, keepdim=True,
    )
    prior_distance = torch.cdist(prior_shape, prior_shape)
    assert torch.allclose(
        prior_distance, source_distance[:, None], atol=1e-5,
    )


def test_boundary_graph_is_evaluated_at_the_provisional_model_pose():
    values = _inputs()
    model = _model().eval()
    captured = {}

    def capture(_module, args):
        captured["position"] = args[1].detach().clone()

    handle = model.boundary.register_forward_pre_hook(capture)
    with torch.inference_mode():
        output = model(**values)
    handle.remove()
    shape, _, _ = centered_reference(values["x1"], values["input_mask"])
    expected = output.com[:, :, None] + torch.einsum(
        "bni,btij->btnj", shape, output.provisional_rotation,
    )
    # The graph precedes the boundary-conditioned COM delta. At initialization
    # that delta is exactly zero, so this checks the precise first-pass pose.
    assert torch.allclose(captured["position"], expected, atol=1e-7)


def test_provisional_and_final_rotation_heads_receive_direct_gradients():
    values = _inputs()
    model = _model()
    output = model(**values)
    shape, centre, _ = centered_reference(values["x1"], values["input_mask"])
    angles = torch.linspace(0.1, 0.7, 7)
    vectors = torch.stack((
        torch.zeros_like(angles), torch.zeros_like(angles), angles,
    ), -1)
    target_rotation = rotation_vector_to_matrix(vectors)[None]
    target = centre[:, None, None] + torch.einsum(
        "bni,btij->btnj", shape, target_rotation,
    )
    target_mask = values["input_mask"][:, None].expand(-1, 7, -1)
    batch = {
        **values,
        "target": target,
        "target_mask": target_mask,
        "family": ["rigid"],
    }
    targets = canonical_targets(
        values["x1"], target, values["input_mask"], target_mask,
    )
    loss = two_pass_physical_loss(
        output, batch, targets, rotation_frame_weights=torch.ones(1, 7),
    )
    loss.total.backward()
    assert model.provisional_kabsch.motion.weight.grad.abs().sum() > 0
    assert model.final_kabsch.motion.weight.grad.abs().sum() > 0


def test_experiment_has_a_non_deployed_checkpoint_contract():
    assert (
        _model().contract_version
        != "v5_generic_boundary_kabsch_physical_v1"
    )


def test_two_pass_node_encoder_does_not_consume_point_mask_as_a_feature():
    assert _model().initial_node[0].in_features == 20
