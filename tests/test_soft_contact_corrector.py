import torch

from dino_mechanics_memory.soft_contact_corrector import (
    SoftPostDeformationContactCorrector, soft_contact_correction_loss,
)


def inputs(height: float):
    position = torch.tensor([[[
        [-0.1, 0.0, height], [0.1, 0.0, height + 0.02],
        [0.0, 0.1, height + 0.04],
    ]] * 4], dtype=torch.float32)
    return {
        "proposal_position": position,
        "physical_hidden": torch.zeros(1, 4, 3, 6),
        "point_mask": torch.ones(1, 3, dtype=torch.bool),
        "radius": torch.tensor([0.2]),
        "causal_envelope": torch.tensor([[0.0, 0.5, 1.0, 0.5]]),
        "boundary_point": torch.tensor([[[0.0, 0.0, 0.0]]]),
        "boundary_normal": torch.tensor([[[0.0, 0.0, 1.0]]]),
        "boundary_mask": torch.ones(1, 1, dtype=torch.bool),
    }


def test_soft_corrector_projects_penetration_and_preserves_shape():
    model = SoftPostDeformationContactCorrector(physical_dim=6)
    values = inputs(-0.02)
    before = values["proposal_position"][:, :, 1] - values["proposal_position"][:, :, 0]
    output = model(**values)
    after = output.position[:, :, 1] - output.position[:, :, 0]
    assert output.minimum_distance.min() >= -1e-6
    assert torch.allclose(before, after, atol=1e-7)


def test_soft_corrector_support_loss_trains_contact_activation():
    model = SoftPostDeformationContactCorrector(physical_dim=6)
    values = inputs(0.04)
    output = model(**values)
    loss = soft_contact_correction_loss(
        output, values["causal_envelope"], values["radius"],
    )
    loss.total.backward()
    assert loss.support_gap > 0
    assert model.gate[-1].bias.grad.abs().sum() > 0


def test_support_loss_prefers_supported_contact():
    model = SoftPostDeformationContactCorrector(physical_dim=6).eval()
    floating = inputs(0.04)
    supported = inputs(0.001)
    with torch.inference_mode():
        floating_loss = soft_contact_correction_loss(
            model(**floating), floating["causal_envelope"], floating["radius"],
        )
        supported_loss = soft_contact_correction_loss(
            model(**supported), supported["causal_envelope"], supported["radius"],
        )
    assert floating_loss.support_gap > supported_loss.support_gap
