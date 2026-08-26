import torch

from dino_mechanics_memory.floor_boundary_graph import floor_as_boundary

from dino_mechanics_memory.model import (
    V4DirectInteractionContext,
    V4HeadlessInteractionEncoder,
    V5InteractionEncoder,
    V5SharedPhysicalModel,
    ballistic_com,
    centered_reference,
)


def inputs(batch=2, points=16, frames=7):
    torch.manual_seed(4)
    x0 = torch.randn(batch, points, 3) * .1
    x0[..., 2] += 1
    x1 = x0.clone()
    x1[..., 2] -= .01
    mask = torch.ones(batch, points, dtype=torch.bool)
    mask[:, -2:] = False
    indices = torch.stack(((torch.arange(points) - 1) % points, (torch.arange(points) + 1) % points), -1)[None].expand(batch, -1, -1)
    neighbours = torch.gather(x1[:, None].expand(-1, points, -1, -1), 2, indices[..., None].expand(-1, -1, -1, 3))
    rest_vectors = neighbours - x1[:, :, None]
    return {
        "x0": x0, "x1": x1, "input_mask": mask,
        "dt": torch.full((batch,), 1 / 30),
        "gravity": torch.tensor([[0., 0., -9.81]]).expand(batch, -1),
        "floor_z": torch.zeros(batch), "reference": x1.clone(),
        "dino": torch.zeros(batch, points, 384), "dino_valid": mask.clone(),
        "neighbour_indices": indices,
        "neighbour_mask": mask[:, :, None].expand(-1, -1, 2).clone(),
        "rest_edge_vectors": rest_vectors,
        "rest_edge_lengths": torch.linalg.vector_norm(rest_vectors, dim=-1),
    }


def test_ballistic_com_uses_two_observations_and_gravity():
    values = inputs(batch=1)
    predicted = ballistic_com(values["x0"], values["x1"], values["input_mask"], values["dt"], values["gravity"], frames=3)
    assert predicted.shape == (1, 3, 3)
    assert predicted[0, 1, 2] < predicted[0, 0, 2]


def test_shared_trunk_receives_com_and_rotation_gradients():
    values = inputs(batch=1)
    model = V5SharedPhysicalModel(16, 7, 0, 1, 4)
    torch.nn.init.normal_(model.core.v42_com_head[-1].weight, std=1e-3)
    output = model(**values)
    (output.com.square().mean() + output.rotation[..., 0, 1].square().mean()).backward()
    assert sum(float(p.grad.abs().sum()) for p in model.trunk_parameters() if p.grad is not None) > 0
    assert model.core.v42_com_head[-1].weight.grad.abs().sum() > 0
    assert model.kabsch.motion.weight.grad.abs().sum() > 0


def test_explicit_single_floor_is_legacy_equivalent():
    values = inputs(batch=1)
    model = V5SharedPhysicalModel(16, 7, 0, 1, 4, boundary_top_k=3).eval()
    with torch.inference_mode():
        legacy = model(**values)
        explicit_values = {**values, **floor_as_boundary(values["floor_z"])}
        explicit = model(**explicit_values)
    assert torch.allclose(legacy.com, explicit.com, atol=1e-7)
    assert torch.allclose(legacy.rotation, explicit.rotation, atol=1e-7)


def test_interaction_encoder_outputs_causal_pointwise_latent_and_auxiliaries():
    values = inputs(batch=1)
    shape, _, _ = centered_reference(values["x1"], values["input_mask"])
    rigid = shape[:, None].expand(-1, 7, -1, -1)
    hidden = torch.randn(1, 7, 16, 6)
    encoder = V5InteractionEncoder(8, 1, 0, physical_dim=6)
    output = encoder(shape, rigid, values["input_mask"], values["floor_z"], hidden)
    assert output.latent.shape == (1, 7, 16, 8)
    assert output.contact_logits.shape == (1, 7, 16)
    assert output.event_time.shape == (1, 7)


def test_headless_interaction_matches_headed_trunk_exactly():
    values = inputs(batch=1)
    shape, _, _ = centered_reference(values["x1"], values["input_mask"])
    rigid = shape[:, None].expand(-1, 7, -1, -1)
    hidden = torch.randn(1, 7, 16, 6)
    headed = V5InteractionEncoder(8, 1, 0, physical_dim=6).eval()
    headless = V4HeadlessInteractionEncoder(8, 1, 0, physical_dim=6).eval()
    headless.load_state_dict({
        name: value for name, value in headed.state_dict().items()
        if name.startswith(("input.", "blocks."))
    })
    with torch.inference_mode():
        expected = headed(
            shape, rigid, values["input_mask"], values["floor_z"], hidden,
        ).latent
        actual = headless(
            shape, rigid, values["input_mask"], values["floor_z"], hidden,
        )
    assert torch.equal(expected, actual)


def test_direct_interaction_context_is_parameter_free_and_masked():
    values = inputs(batch=1)
    shape, _, _ = centered_reference(values["x1"], values["input_mask"])
    rigid = shape[:, None].expand(-1, 7, -1, -1)
    hidden = torch.randn(1, 7, 16, 6)
    direct = V4DirectInteractionContext(physical_dim=6)
    output = direct(
        shape, rigid, values["input_mask"], values["floor_z"], hidden,
    )
    assert output.shape == (1, 7, 16, 16)
    assert not list(direct.parameters())
    assert torch.count_nonzero(output[:, :, -2:]) == 0
