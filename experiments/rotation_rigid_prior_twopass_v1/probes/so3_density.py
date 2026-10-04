"""Shared machinery for a density over SO(3) with a physics prior.

Row-vector convention throughout: world points are `com + cloud @ R`.

The physics prior is the seated COM height -- the height of the centre of mass
once the body is set down on the plane in orientation R. Its minima are the
statically stable faces, which is exactly the prior we want, and it reduces to a
single matrix product per candidate:

    ((cloud @ R) . n)_i = cloud_i . (R @ n)

so a whole grid of candidates costs one [N,3] x [3,G] matmul rather than G
rotations of the cloud. That is what makes a dense grid affordable here, where
IPDF's level-5 HEALPix grid (2.36M points) would not be.
"""
from __future__ import annotations

import torch


def so3_grid(count: int, seed: int = 0, device=None, dtype=torch.float64) -> torch.Tensor:
    """`count` rotations covering SO(3), via Shoemake's uniform quaternions."""
    generator = torch.Generator().manual_seed(seed)
    u = torch.rand(count, 3, generator=generator, dtype=torch.float64)
    root1, root2 = (1 - u[:, 0]).sqrt(), u[:, 0].sqrt()
    angle1, angle2 = 2 * torch.pi * u[:, 1], 2 * torch.pi * u[:, 2]
    quaternion = torch.stack((
        root1 * angle1.sin(), root1 * angle1.cos(),
        root2 * angle2.sin(), root2 * angle2.cos(),
    ), -1)
    return quaternion_to_matrix(quaternion.to(dtype=dtype, device=device))


def quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """[...,4] (x,y,z,w) -> [...,3,3] proper rotation, row-vector convention."""
    x, y, z, w = quaternion.unbind(-1)
    matrix = torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), -1).reshape(*quaternion.shape[:-1], 3, 3)
    # Row-vector convention: p' = p @ R, so transpose the usual column form.
    return matrix.transpose(-1, -2)


def seated_heights(cloud: torch.Tensor, grid: torch.Tensor, normal: torch.Tensor,
                   mask: torch.Tensor | None = None,
                   chunk: int = 8192) -> torch.Tensor:
    """Seated COM height for every candidate in `grid`. [G]

    `cloud` is [N,3] centred on the centre of mass, `normal` the plane's unit
    normal. Lower is more stable; the minima over SO(3) are the stable faces.
    """
    points = cloud if mask is None else cloud[mask]
    out = []
    for start in range(0, grid.shape[0], chunk):
        block = grid[start:start + chunk]
        # [G,3]: where the plane normal points in each candidate's body frame
        directions = block @ normal
        # [N,G] signed heights, then the lowest point sets the seat
        projected = points @ directions.transpose(-1, -2)
        out.append(-projected.min(0).values)
    return torch.cat(out)


def log_physics_prior(cloud: torch.Tensor, grid: torch.Tensor, normal: torch.Tensor,
                      temperature: float, radius: float,
                      mask: torch.Tensor | None = None) -> torch.Tensor:
    """Unnormalised log prior favouring statically stable orientations. [G]

    Heights are scaled by the object's radius so one temperature works across
    objects of different size.
    """
    heights = seated_heights(cloud, grid, normal, mask)
    return -(heights / max(radius, 1e-8)) / temperature


def geodesic_degrees(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise-broadcast geodesic angle in degrees between rotations."""
    product = a.transpose(-1, -2) @ b
    trace = product.diagonal(dim1=-2, dim2=-1).sum(-1)
    cosine = ((trace - 1) / 2).clamp(-1.0, 1.0)
    return cosine.arccos() * (180.0 / torch.pi)
