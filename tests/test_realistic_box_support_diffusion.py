import torch

from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser
from experiments.realistic_box_support_diffusion_v1.core import (
    axis_bounds,
    decode_boundary_chart,
    encode_boundary_chart,
    plane_features,
    signed_plane_minimum,
)
from experiments.realistic_box_support_diffusion_v1.model import (
    BoundaryConditionedDenoiser,
    initialize_protected_from_floor,
)
from experiments.realistic_box_support_diffusion_v1.ranker import CandidateRanker


def example(box=True):
    point = torch.tensor([[
        [0.0, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.5, 0.0, 0.0],
        [0.0, -0.5, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0],
    ]])
    normal = torch.tensor([[
        [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0],
    ]])
    mask = torch.ones(1, 6, dtype=torch.bool)
    if not box:
        mask[:, 1:] = False
    reference = torch.tensor([[[-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]]])
    rotation = torch.eye(3)[None, None].repeat(1, 3, 1, 1)
    com = torch.tensor([[[0.0, 0.0, 0.1], [0.2, -0.2, 0.2], [0.35, 0.1, 0.1]]])
    return {
        "observed_com": torch.tensor([[0.0, 0.0, 0.1]]),
        "observed_rotation": torch.eye(3)[None], "com": com, "rotation": rotation,
        "radius": torch.tensor([0.2]), "physics_reference": reference,
        "physics_boundary_point": point, "physics_boundary_normal": normal,
        "physics_boundary_mask": mask,
    }


def test_chart_round_trip_floor_and_box():
    for box in (False, True):
        data = example(box)
        if not box:
            # The preserved floor checkpoint clips its raw clearance latent at
            # six, so this round-trip test stays inside that established chart.
            data["com"][..., 2] = torch.tensor([0.10, 0.11, 0.12])
        data = encode_boundary_chart(data)
        com, rotation, feasible = decode_boundary_chart(
            data["token"], data["observed_com"], data["observed_rotation"], data["radius"],
            data["physics_reference"], data["physics_boundary_point"],
            data["physics_boundary_normal"], data["physics_boundary_mask"],
        )
        assert torch.allclose(com, data["com"], atol=2e-4)
        assert torch.allclose(rotation, data["rotation"], atol=2e-5)
        assert feasible.all()


def test_decoder_adapts_to_resized_box_without_penetration():
    data = encode_boundary_chart(example(True))
    point = data["physics_boundary_point"].clone()
    point[:, 1, 0] = -0.35; point[:, 2, 0] = 0.35
    point[:, 3, 1] = -0.40; point[:, 4, 1] = 0.40
    point[:, 5, 2] = 0.70
    com, rotation, feasible = decode_boundary_chart(
        data["token"], data["observed_com"], data["observed_rotation"], data["radius"],
        data["physics_reference"], point, data["physics_boundary_normal"],
        data["physics_boundary_mask"],
    )
    gap = signed_plane_minimum(
        com, rotation, data["physics_reference"], point,
        data["physics_boundary_normal"], data["physics_boundary_mask"], data["radius"],
    )
    assert feasible.all()
    assert gap.min() >= -1e-5


def test_plane_order_invariance():
    data = example(True)
    identity = torch.eye(3)[None, None]
    expected = axis_bounds(
        identity, data["physics_reference"], data["physics_boundary_point"],
        data["physics_boundary_normal"], data["physics_boundary_mask"],
    )
    order = torch.tensor([4, 0, 5, 2, 1, 3])
    actual = axis_bounds(
        identity, data["physics_reference"], data["physics_boundary_point"][:, order],
        data["physics_boundary_normal"][:, order], data["physics_boundary_mask"][:, order],
    )
    for left, right in zip(expected, actual):
        assert torch.equal(left, right)
    features = plane_features(data)
    shuffled = dict(data)
    shuffled["physics_boundary_point"] = data["physics_boundary_point"][:, order]
    shuffled["physics_boundary_normal"] = data["physics_boundary_normal"][:, order]
    assert torch.allclose(features[:, order], plane_features(shuffled))


def test_boundary_denoiser_is_plane_order_invariant():
    torch.manual_seed(1)
    model = BoundaryConditionedDenoiser(6, 13, 5).eval()
    noisy = torch.randn(2, 5, 6); step = torch.tensor([2, 3])
    condition = torch.randn(2, 13); planes = torch.randn(2, 6, 5)
    mask = torch.ones(2, 6, dtype=torch.bool); order = torch.tensor([3, 0, 5, 2, 1, 4])
    expected = model(noisy, step, condition, planes, mask)
    actual = model(noisy, step, condition, planes[:, order], mask[:, order])
    assert torch.allclose(expected, actual, atol=1e-6)


def test_protected_model_preserves_floor_exactly():
    torch.manual_seed(3)
    condition_dim, frames = 13, 5
    base = TemporalDenoiser(6, condition_dim, frames)
    state = {"model": base.state_dict()}
    model = initialize_protected_from_floor(state, condition_dim, frames, torch.device("cpu"))
    noisy = torch.randn(2, frames, 6); step = torch.tensor([1, 4])
    condition = torch.randn(2, condition_dim); planes = torch.randn(2, 6, 5)
    floor_mask = torch.zeros(2, 6, dtype=torch.bool); floor_mask[:, 0] = True
    assert torch.equal(
        model(noisy, step, condition, planes, floor_mask),
        model.base(noisy, step, condition),
    )


def test_candidate_ranker_is_plane_order_invariant():
    torch.manual_seed(5)
    model = CandidateRanker(condition_dim=12)
    condition = torch.randn(2, 12)
    planes = torch.randn(2, 6, 5)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    candidates = torch.randn(2, 4, 8, 6)
    physics = torch.randn(2, 4, 7)
    order = torch.tensor([2, 0, 5, 1, 4, 3])
    expected = model(condition, planes, mask, candidates, physics)
    actual = model(condition, planes[:, order], mask[:, order], candidates, physics)
    assert torch.allclose(expected, actual, atol=1e-6)
