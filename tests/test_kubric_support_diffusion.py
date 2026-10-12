import torch

from experiments.kubric_clearance_diffusion_v1.evaluate_support_chart import kinematic_rest_mask
from experiments.kubric_clearance_diffusion_v1.support_core import support_chart_rotation
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like


def test_null_plan_has_no_contact_and_keeps_no_face_token():
    plan = torch.randn(3, 5)

    null_plan = null_plan_like(plan)

    assert torch.equal(null_plan[:, :4], torch.zeros(3, 4))
    assert torch.equal(null_plan[:, 4], torch.ones(3))


def test_support_chart_is_proper_rotation_and_preserves_inactive_pose():
    rotation = torch.eye(3).repeat(2, 3, 1, 1)
    support_up = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    active = torch.tensor([[True, True, False], [False, False, False]])

    chart = support_chart_rotation(rotation, support_up[:, None].expand(-1, 3, -1), active)

    identity = torch.eye(3).expand_as(chart)
    assert torch.allclose(chart.transpose(-1, -2) @ chart, identity, atol=1e-6)
    assert torch.allclose(torch.linalg.det(chart), torch.ones(2, 3), atol=1e-6)
    assert torch.allclose(chart[0, :2, :, 2], support_up[0].expand(2, -1), atol=1e-6)
    assert torch.equal(chart[0, 2], rotation[0, 2])
    assert torch.equal(chart[1], rotation[1])


def test_kinematic_rest_requires_a_persistent_terminal_run():
    com = torch.tensor([[[0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.0]],
                        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]])
    rotation = torch.eye(3).repeat(2, 3, 1, 1)
    clearance = torch.zeros(2, 3)
    observed_com = torch.zeros(2, 3)
    observed_rotation = torch.eye(3).repeat(2, 1, 1)
    radius = torch.ones(2)

    mask = kinematic_rest_mask(
        com, rotation, clearance, observed_com, observed_rotation, radius,
        speed_threshold=0.05, angular_threshold=10.0, minimum_frames=2,
    )

    assert torch.equal(mask[0], torch.tensor([False, True, True]))
    assert not mask[1].any()
