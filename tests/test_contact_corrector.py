import torch

from dino_mechanics_memory.contact_corrector import (
    AngularContactOutput, ContactCorrectionOutput,
    GaussianAngularContactCorrector, GaussianContactRigidCorrector,
    angular_contact_loss, axis_angle_rotation, contact_corrector_loss,
    point_plane_distance,
)
from dino_mechanics_memory.unified_contact_corrector import (
    UnifiedContactOutput, UnifiedSE3ContactCorrector,
    UnifiedSE3ContactCorrectorV2, unified_contact_loss,
)


def _inputs(floor=0.0):
    batch, frames, points, hidden = 2, 5, 6, 8
    shape = torch.randn(batch, points, 3) * 0.1
    shape = shape - shape.mean(1, keepdim=True)
    com = torch.zeros(batch, frames, 3)
    com[..., 2] = torch.linspace(0.15, -0.1, frames)
    rotation = torch.eye(3).expand(batch, frames, 3, 3).clone()
    physical = torch.randn(batch, frames, points, hidden)
    mask = torch.ones(batch, points, dtype=torch.bool)
    radius = torch.linalg.vector_norm(shape, dim=-1).amax(1)
    observed = torch.tensor([[0., 0., 0.2], [0., 0., 0.2]])
    point = torch.tensor([[[0., 0., floor]]]).expand(batch, -1, -1).clone()
    normal = torch.tensor([[[0., 0., 1.]]]).expand(batch, -1, -1).clone()
    valid = torch.ones(batch, 1, dtype=torch.bool)
    return com, rotation, shape, physical, mask, radius, observed, point, normal, valid


def test_corrector_is_finite_and_nonpenetrating():
    model = GaussianContactRigidCorrector(physical_dim=8, hidden_dim=16)
    values = _inputs()
    output = model(
        *values, boundary_velocity=torch.zeros(2, 1, 3),
    )
    assert output.position.shape == (2, 5, 6, 3)
    assert torch.isfinite(output.position).all()
    assert output.position[..., 2].amin() >= -1e-6


def test_corrector_accepts_multiple_permuted_planes():
    model = GaussianContactRigidCorrector(physical_dim=8, hidden_dim=16).eval()
    values = list(_inputs())
    wall_point = torch.tensor([[[0.3, 0., 0.]]]).expand(2, -1, -1)
    wall_normal = torch.tensor([[[-1., 0., 0.]]]).expand(2, -1, -1)
    values[-3] = torch.cat((values[-3], wall_point), 1)
    values[-2] = torch.cat((values[-2], wall_normal), 1)
    values[-1] = torch.ones(2, 2, dtype=torch.bool)
    first = model(*values).com
    order = torch.tensor([1, 0])
    values[-3], values[-2], values[-1] = (
        values[-3][:, order], values[-2][:, order], values[-1][:, order],
    )
    second = model(*values).com
    assert torch.allclose(first, second, atol=1e-6)


def test_point_plane_distance_accepts_trajectories():
    position = torch.randn(2, 5, 6, 3)
    point = torch.randn(2, 3, 3)
    normal = torch.randn(2, 3, 3)
    assert point_plane_distance(position, point, normal).shape == (2, 5, 6, 3)


def test_axis_angle_rotation_is_proper():
    rotation = axis_angle_rotation(torch.tensor([[0.2, -0.1, 0.3]]))
    assert torch.allclose(rotation @ rotation.transpose(-1, -2), torch.eye(3)[None], atol=1e-5)
    assert torch.allclose(torch.linalg.det(rotation), torch.ones(1), atol=1e-5)


def test_axis_angle_rotation_has_first_order_gradient_at_identity():
    vector = torch.zeros(1, 3, requires_grad=True)
    rotation = axis_angle_rotation(vector)
    # Off-diagonal entries are first-order in the corresponding rotation
    # vector component; a zero gradient here makes a zero-initialized head dead.
    rotation[0, 0, 1].backward()
    assert vector.grad is not None
    assert vector.grad.abs().sum() > 0


def test_angular_corrector_preserves_rigidity_and_nonpenetration():
    com, rotation, shape, physical, mask, radius, _, point, normal, valid = _inputs()
    model = GaussianAngularContactCorrector(physical_dim=8, hidden_dim=16)
    output = model(com, rotation, shape, physical, mask, radius, point, normal, valid)
    assert output.rotation.shape == (2, 5, 3, 3)
    assert output.position[..., 2].amin() >= -1e-6
    reconstructed = output.com[:, :, None] + torch.einsum(
        "bni,btij->btnj", shape, output.rotation,
    )
    assert torch.allclose(output.position, reconstructed, atol=1e-6)


def test_linear_loss_penalizes_sliding_when_solver_is_resting():
    target = torch.zeros(1, 3, 1, 3)
    target_mask = torch.ones(1, 3, 1, dtype=torch.bool)
    plane = torch.zeros(1, 1, 3)
    normal = torch.tensor([[[0., 0., 1.]]])
    boundary_mask = torch.ones(1, 1, dtype=torch.bool)
    stationary_com = torch.zeros(1, 3, 3)
    sliding_com = stationary_com.clone()
    sliding_com[0, :, 0] = torch.tensor([0.02, 0.04, 0.06])

    def output(com):
        return ContactCorrectionOutput(
            com, com[:, :, None], torch.ones(1, 3), torch.zeros(1, 3),
            torch.zeros_like(com),
        )

    common = dict(
        target=target, target_mask=target_mask,
        proposal_com=stationary_com, radius=torch.ones(1),
        boundary_point=plane, boundary_normal=normal,
        boundary_mask=boundary_mask, observed_com=torch.zeros(1, 3),
    )
    still = contact_corrector_loss(output(stationary_com), **common)
    sliding = contact_corrector_loss(output(sliding_com), **common)
    assert sliding.rest_velocity > still.rest_velocity
    assert sliding.total > still.total


def test_angular_loss_penalizes_projection_lift_and_support_gap():
    target = torch.zeros(1, 3, 1, 3)
    mask = torch.ones(1, 3, 1, dtype=torch.bool)
    rotation = torch.eye(3).expand(1, 3, 3, 3).clone()
    plane = torch.zeros(1, 1, 3)
    normal = torch.tensor([[[0., 0., 1.]]])
    boundary_mask = torch.ones(1, 1, dtype=torch.bool)
    corrected_com = torch.zeros(1, 3, 3)

    def output(height):
        com = corrected_com.clone()
        com[..., 2] = height
        return AngularContactOutput(
            com, rotation, com[:, :, None], torch.ones(1, 3),
            torch.full((1, 3), height), torch.zeros(1, 3, 3),
        )

    common = dict(
        target_rotation=rotation, target_position=target, target_mask=mask,
        valid_rotation=torch.ones(1, 3, dtype=torch.bool),
        proposal_rotation=rotation, radius=torch.ones(1),
        boundary_point=plane, boundary_normal=normal,
        boundary_mask=boundary_mask, corrected_com=corrected_com,
    )
    supported = angular_contact_loss(output(0.0), **common)
    floating = angular_contact_loss(output(0.1), **common)
    assert floating.support_gap > supported.support_gap
    assert floating.projection_shift > supported.projection_shift
    assert floating.total > supported.total


def test_unified_corrector_is_rigid_nonpenetrating_and_plane_permutation_invariant():
    com, rotation, shape, physical, mask, radius, observed, point, normal, valid = _inputs()
    wall_point = torch.tensor([[[0.3, 0., 0.]]]).expand(2, -1, -1)
    wall_normal = torch.tensor([[[-1., 0., 0.]]]).expand(2, -1, -1)
    point = torch.cat((point, wall_point), 1)
    normal = torch.cat((normal, wall_normal), 1)
    valid = torch.ones(2, 2, dtype=torch.bool)
    model = UnifiedSE3ContactCorrector(
        physical_dim=8, hidden_dim=16, boundary_top_k=2,
    ).eval()
    with torch.no_grad():
        model.velocity_delta.weight.normal_(0, 0.02)
        model.axis_angle.weight.normal_(0, 0.02)
    first = model(com, rotation, shape, physical, mask, radius, observed, point, normal, valid)
    order = torch.tensor([1, 0])
    second = model(
        com, rotation, shape, physical, mask, radius, observed,
        point[:, order], normal[:, order], valid[:, order],
    )
    assert torch.allclose(first.position, second.position, atol=1e-6)
    assert first.position[..., 2].amin() >= -1e-6
    reconstructed = first.com[:, :, None] + torch.einsum(
        "bni,btij->btnj", shape, first.rotation,
    )
    assert torch.allclose(first.position, reconstructed, atol=1e-6)


def test_unified_loss_stops_com_without_stopping_target_spin_and_penalizes_floating():
    frames = 4
    target = torch.zeros(1, frames, 1, 3)
    target_mask = torch.ones(1, frames, 1, dtype=torch.bool)
    angles = torch.tensor([[0.0, 0.1, 0.2, 0.3]])
    vectors = torch.zeros(1, frames, 3)
    vectors[..., 2] = angles
    target_rotation = axis_angle_rotation(vectors)
    identity = torch.eye(3).expand(1, frames, 3, 3).clone()
    com = torch.zeros(1, frames, 3)
    plane = torch.zeros(1, 1, 3)
    normal = torch.tensor([[[0., 0., 1.]]])
    boundary_mask = torch.ones(1, 1, dtype=torch.bool)

    def output(rotation, height=0.0, slide=0.0):
        value_com = com.clone()
        value_com[0, :, 0] = torch.arange(frames) * slide
        value_com[..., 2] = height
        return UnifiedContactOutput(
            value_com, rotation, value_com[:, :, None],
            torch.ones(1, frames), torch.full((1, frames), height),
            torch.zeros(1, frames, 3), torch.zeros(1, frames, 3),
        )

    common = dict(
        target_position=target, target_mask=target_mask,
        target_rotation=target_rotation,
        valid_rotation=torch.ones(1, frames, dtype=torch.bool),
        proposal_com=com, proposal_rotation=identity, radius=torch.ones(1),
        observed_com=torch.zeros(1, 3), boundary_point=plane,
        boundary_normal=normal, boundary_mask=boundary_mask,
    )
    matched = unified_contact_loss(output(target_rotation), **common)
    frozen = unified_contact_loss(output(identity), **common)
    sliding = unified_contact_loss(output(target_rotation, slide=0.03), **common)
    floating = unified_contact_loss(output(target_rotation, height=0.1), **common)
    assert frozen.angular_velocity > matched.angular_velocity
    assert frozen.spin_preservation > matched.spin_preservation
    assert sliding.rest_com_velocity > matched.rest_com_velocity
    assert sliding.tangential_rest_com_velocity > matched.tangential_rest_com_velocity
    assert floating.support_gap > matched.support_gap
    assert floating.tail_floating > matched.tail_floating


def test_unified_v2_has_disjoint_branch_states_and_higher_angular_lr():
    values = _inputs()
    model = UnifiedSE3ContactCorrectorV2(
        physical_dim=8, hidden_dim=16, boundary_top_k=3,
    )
    output = model(*values, boundary_velocity=torch.zeros(2, 1, 3))
    assert torch.isfinite(output.position).all()
    assert output.position[..., 2].amin() >= -1e-6
    groups = model.optimizer_parameter_groups(5e-5)
    assert [group["lr"] for group in groups] == [5e-5, 1e-4]
    parameter_ids = [{id(parameter) for parameter in group["params"]} for group in groups]
    assert parameter_ids[0].isdisjoint(parameter_ids[1])
    assert parameter_ids[0] | parameter_ids[1] == {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
