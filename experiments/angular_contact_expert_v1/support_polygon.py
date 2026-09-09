"""Exact support-polygon stability, replacing a surrogate that was wrong in the
case that mattered.

WHY THE OLD ONE WAS WRONG
`stability.support_margin` measured

    |COM_projected - contact_centroid| / contact_spread

so a body balanced on a *tiny* contact patch scored well as long as its centre of
mass sat above that patch. Dividing by the spread normalises away the extent of
the support, which is precisely the quantity that decides whether a pose is
possible. Measured on the rollout the user flagged:

    without projection: footprint extent 0.299r, COM offset 0.243r -> margin 2.26
    with    projection: footprint extent 0.222r, COM offset 0.077r -> margin 0.94

The projection shrank the footprint and perched the body on its end, and the
metric called that a large improvement. The render disagreed, and the render was
right.

THE CORRECT CRITERION
A rigid body resting under gravity is stable iff the vertical through its centre
of mass passes through the convex hull of its contact points. So:

    margin = max over hull edges of  outward_normal . (COM_projected - edge_point)

normalised by object radius. Negative means inside the hull (stable), positive
means outside (it must topple). A degenerate hull -- a point or a line -- has no
interior, so no COM position makes it stable, and that is reported rather than
divided away.

This is not differentiable, which is fine: it is used as a metric and as the
objective of a deterministic search, never through a gradient. That freedom is
exactly what the earlier surrogate was paying for.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

# A hull thinner than this (in object radii) has no usable interior: resting on
# it is balancing, not support.
MIN_EXTENT = 0.05
# Reported margin for a degenerate hull. Larger than any plausible in-hull
# value, so such frames always count as unstable.
DEGENERATE_MARGIN = 2.0


def support_margin_hull(
    contact_points_2d: np.ndarray, com_2d: np.ndarray, radius: float,
) -> tuple[float, bool]:
    """Signed distance from the COM projection to the support-polygon boundary.

    Returns (margin_in_radii, well_posed). Negative margin = inside = stable.
    `well_posed` is False when the contact set cannot form a polygon at all.
    """
    if contact_points_2d.shape[0] < 3:
        return DEGENERATE_MARGIN, False
    try:
        hull = ConvexHull(contact_points_2d)
    except QhullError:
        # Collinear or coincident contacts: a line or a point, no interior.
        return DEGENERATE_MARGIN, False

    vertices = contact_points_2d[hull.vertices]
    extent = float(
        np.linalg.norm(vertices[:, None] - vertices[None], axis=-1).max()
    ) / max(radius, 1e-9)
    if extent < MIN_EXTENT:
        return DEGENERATE_MARGIN, False

    # Outward edge normals of a convex polygon, oriented by the hull winding.
    edge = np.roll(vertices, -1, axis=0) - vertices
    normal = np.stack((edge[:, 1], -edge[:, 0]), axis=-1)
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = normal / np.clip(length, 1e-12, None)
    signed = ((com_2d[None] - vertices) * normal).sum(-1)
    # Winding may be either way; the interior is the side where all are negative.
    margin = float(min(signed.max(), (-signed).max()))
    return margin / max(radius, 1e-9), True


def frame_margin(
    position: np.ndarray, com: np.ndarray, active: np.ndarray,
    plane_normal: np.ndarray, radius: float, contact_band: float = 0.05,
) -> tuple[float, bool]:
    """Support margin for one frame, given the dominant contact plane normal."""
    points = position[active]
    if points.shape[0] < 3:
        return DEGENERATE_MARGIN, False
    along = points @ plane_normal
    lowest = float(along.min())
    contact = points[(along - lowest) <= contact_band * radius]

    # Work in the plane: build any orthonormal basis perpendicular to the normal.
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(plane_normal @ reference)) > 0.9:
        reference = np.array([1.0, 0.0, 0.0])
    u = np.cross(plane_normal, reference)
    u /= max(np.linalg.norm(u), 1e-12)
    v = np.cross(plane_normal, u)
    basis = np.stack((u, v), axis=-1)
    return support_margin_hull(contact @ basis, com @ basis, radius)
