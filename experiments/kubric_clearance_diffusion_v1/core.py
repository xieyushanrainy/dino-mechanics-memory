from __future__ import annotations

import torch

from experiments.diffusion_rigid_trace_v1.core import encode_increments, so3_exp


CHANNELS = 6
CLEARANCE_SCALE = 0.02


def inverse_softplus(value):
    return value + torch.log(-torch.expm1(-value))


def make_targets(data):
    rotation_step = encode_increments(
        data["observed_rotation"], data["rotation"], data["observed_com"],
        data["com"], data["radius"], False,
    )
    previous = torch.cat((data["observed_com"][:, None], data["com"][:, :-1]), 1)
    delta = (data["com"] - previous) / data["radius"][:, None, None].clamp_min(1e-6)
    rotated = torch.einsum("bni,btij->btnj", data["physics_reference"], data["rotation"])
    normal = torch.nn.functional.normalize(data["physics_boundary_normal"][:, 0], dim=-1)
    point = data["physics_boundary_point"][:, 0]
    gap = (
        torch.einsum("bti,bi->bt", data["com"] - point[:, None], normal)
        + torch.einsum("btni,bi->btn", rotated, normal).amin(-1)
    ) / data["radius"][:, None].clamp_min(1e-6)
    clearance = gap.clamp_min(5e-5)
    latent = inverse_softplus(clearance / CLEARANCE_SCALE).clamp(-6, 6)
    data["token"] = torch.cat((rotation_step, delta[..., :2], latent[..., None]), -1)
    data["target_clearance"] = clearance
    return data


def decode(token, observed_com, observed_rotation, radius, reference,
           boundary_point, boundary_normal):
    normal = torch.nn.functional.normalize(boundary_normal[:, 0], dim=-1)
    if not bool((normal[:, 2] > 0.999).all()):
        raise ValueError("v1 clearance decoder requires an upward z floor")
    point = boundary_point[:, 0]
    com, rotation = observed_com, observed_rotation
    coms, rotations, clearances = [], [], []
    for frame in range(token.shape[1]):
        rotation = rotation @ so3_exp(token[:, frame, :3])
        candidate = com.clone()
        candidate[:, :2] = candidate[:, :2] + token[:, frame, 3:5] * radius[:, None]
        rotated = torch.einsum("bni,bij->bnj", reference, rotation)
        support = torch.einsum("bni,bi->bn", rotated, normal).amin(-1)
        clearance = torch.nn.functional.softplus(token[:, frame, 5]) * CLEARANCE_SCALE
        normal_coordinate = (point * normal).sum(-1) - support + clearance * radius
        candidate[:, 2] = normal_coordinate
        com = candidate
        coms.append(com)
        rotations.append(rotation)
        clearances.append(clearance)
    return torch.stack(coms, 1), torch.stack(rotations, 1), torch.stack(clearances, 1)


@torch.no_grad()
def sample_x0(model, abar, condition, shape, generator):
    x = torch.randn(shape, device=condition.device, generator=generator)
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((shape[0],), index, device=condition.device, dtype=torch.long)
        clean = model(x, step, condition).clamp(-6, 6)
        a = abar[index]
        epsilon = (x - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
        if index:
            x = torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon
        else:
            x = clean
    return x
