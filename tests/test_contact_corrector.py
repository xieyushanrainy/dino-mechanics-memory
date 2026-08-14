import torch

from dino_mechanics_memory.contact_corrector import (
    GaussianAngularContactCorrector, GaussianContactRigidCorrector,
    JointGaussianContactStateCorrector, axis_angle_rotation,
    balanced_contact_losses, point_plane_distance,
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


def test_joint_corrector_updates_one_rigid_state_and_preserves_constraints():
    com, rotation, shape, physical, mask, radius, observed, point, normal, valid = _inputs()
    model = JointGaussianContactStateCorrector(physical_dim=8, hidden_dim=16)
    output = model(com, rotation, shape, physical, mask, radius, observed, point, normal, valid)
    reconstructed = output.com[:, :, None] + torch.einsum("bni,btij->btnj", shape, output.rotation)
    assert torch.allclose(output.position, reconstructed, atol=1e-6)
    assert output.position[..., 2].amin() >= -1e-6
    assert output.linear_correction.shape == (2, 5, 3)
    assert output.angular_correction.shape == (2, 5, 3)


def test_balanced_losses_are_finite():
    com, rotation, shape, physical, mask, radius, observed, point, normal, valid = _inputs()
    model = JointGaussianContactStateCorrector(physical_dim=8, hidden_dim=16)
    output = model(com, rotation, shape, physical, mask, radius, observed, point, normal, valid)
    target = output.position.detach().clone()
    target_mask = mask[:, None].expand(-1, target.shape[1], -1)
    losses = balanced_contact_losses(
        output, output.com.detach(), rotation, target, target_mask,
        torch.ones(2, 5, dtype=torch.bool), com, rotation, radius,
        point, normal, valid,
    )
    assert torch.isfinite(losses.linear)
    assert torch.isfinite(losses.angular)
