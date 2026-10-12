from __future__ import annotations

import torch

from experiments.diffusion_rigid_trace_v1.core import so3_exp
from .core import CLEARANCE_SCALE


def support_chart_rotation(rotation, support_up, active):
    """Use support-up plus generated heading as a native SO(3) coordinate chart.

    The third matrix column is the body-frame world-up direction used by this
    project's stable-face probes.  Preserve the generated first-column heading
    after projecting it into the selected support plane, then rebuild a proper
    right-handed frame.  `active=False` leaves the generated rotation unchanged.
    """
    z = torch.nn.functional.normalize(support_up, dim=-1)
    raw_x = rotation[..., :, 0]
    x = raw_x - (raw_x * z).sum(-1, keepdim=True) * z
    raw_y = rotation[..., :, 1]
    fallback = raw_y - (raw_y * z).sum(-1, keepdim=True) * z
    use_fallback = torch.linalg.vector_norm(x, dim=-1, keepdim=True) < 1e-5
    x = torch.where(use_fallback, fallback, x)
    x = torch.nn.functional.normalize(x, dim=-1)
    y = torch.cross(z, x, dim=-1)
    chart = torch.stack((x, y, z), -1)
    return torch.where(active[..., None, None], chart, rotation)


def decode_support_chart(token, observed_com, observed_rotation, radius, reference,
                         boundary_point, boundary_normal, support_up, rest_mask):
    """Clearance decoder with support-relative rotation on labelled rest frames."""
    normal = torch.nn.functional.normalize(boundary_normal[:, 0], dim=-1)
    if not bool((normal[:, 2] > 0.999).all()):
        raise ValueError("support chart v1 requires an upward z floor")
    point = boundary_point[:, 0]
    com, rotation = observed_com, observed_rotation
    coms, rotations, clearances = [], [], []
    for frame in range(token.shape[1]):
        rotation = rotation @ so3_exp(token[:, frame, :3])
        rotation = support_chart_rotation(rotation, support_up, rest_mask[:, frame])
        candidate = com.clone()
        candidate[:, :2] = candidate[:, :2] + token[:, frame, 3:5] * radius[:, None]
        rotated = torch.einsum("bni,bij->bnj", reference, rotation)
        support = torch.einsum("bni,bi->bn", rotated, normal).amin(-1)
        clearance = torch.nn.functional.softplus(token[:, frame, 5]) * CLEARANCE_SCALE
        candidate[:, 2] = (point * normal).sum(-1) - support + clearance * radius
        com = candidate
        coms.append(com); rotations.append(rotation); clearances.append(clearance)
    return torch.stack(coms, 1), torch.stack(rotations, 1), torch.stack(clearances, 1)

