"""Enumerate the poses a rigid body can actually rest in on a plane.

WHY THIS EXISTS
A rigid body at rest on a plane is not at a free point of SO(3). It sits on one
face of its convex hull, and only on a face whose support polygon contains the
projected centre of mass -- otherwise it topples. So the resting pose is a
DISCRETE choice plus one continuous degree of freedom (heading about the vertical).

Two consequences for the model:

  * Predicting which face is down is a CLASSIFICATION problem. A softmax over
    discrete candidates cannot average two modes into a midpoint, which is the
    mechanism behind both the 43-45 deg plateau and the impossible balance poses.
  * Every candidate IS a statically stable pose, so an impossible pose becomes
    unrepresentable rather than something a projection has to repair afterwards.

This module only enumerates. The scoring head is in `e25_stable_pose_head.py`.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

# A face smaller than this fraction of the largest is a sliver of the hull, not a
# surface the object rests on.
MIN_AREA_FRACTION = 0.02
# Two candidates whose downward directions differ by less than this are the same
# resting configuration.
MERGE_DEGREES = 12.0


def _rotation_taking(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Row-vector rotation with `source @ R == target`, for unit vectors."""
    source = source / max(np.linalg.norm(source), 1e-12)
    target = target / max(np.linalg.norm(target), 1e-12)
    axis = np.cross(source, target)
    sine = np.linalg.norm(axis)
    cosine = float(source @ target)
    if sine < 1e-8:
        if cosine > 0:
            return np.eye(3)
        # Antiparallel: rotate by pi about any axis perpendicular to source.
        helper = np.array([1.0, 0.0, 0.0])
        if abs(float(source @ helper)) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        axis = np.cross(source, helper)
        axis /= np.linalg.norm(axis)
        outer = np.outer(axis, axis)
        return (2 * outer - np.eye(3)).T
    axis = axis / sine
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.arctan2(sine, cosine)
    column = (np.cos(angle) * np.eye(3) + np.sin(angle) * cross
              + (1 - np.cos(angle)) * outer_product(axis))
    return column.T


def outer_product(axis: np.ndarray) -> np.ndarray:
    return np.outer(axis, axis)


def enumerate_stable_poses(points: np.ndarray,
                           min_area_fraction: float = MIN_AREA_FRACTION,
                           merge_degrees: float = MERGE_DEGREES) -> list[dict]:
    """Candidate resting poses for a point cloud, in its own frame.

    Returns one entry per candidate with:
      normal   the hull-face outward normal, in body coordinates. Resting on this
               face means rotating so this normal points DOWN.
      rotation the row-vector rotation that achieves that, with heading left at an
               arbitrary but fixed choice.
      margin   signed distance from the projected centre of mass to the face
               polygon's boundary, in object radii. Negative is inside, i.e.
               stable; positive means the object would topple off this face.
      area     face area as a fraction of the largest face.
      stable   whether the margin is negative.
    """
    centre = points.mean(0)
    centred = points - centre
    radius = max(float(np.linalg.norm(centred, axis=-1).max()), 1e-9)
    try:
        hull = ConvexHull(centred)
    except (QhullError, ValueError):
        return []

    # Group coplanar simplices into faces by their plane equation, so a square
    # face triangulated into two simplices becomes one candidate.
    planes = {}
    for index, equation in enumerate(hull.equations):
        key = tuple(np.round(equation, 3))
        planes.setdefault(key, []).append(index)

    candidates = []
    for equation, simplices in planes.items():
        normal = np.array(equation[:3], dtype=float)
        offset = float(equation[3])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        vertices = np.unique(
            np.concatenate([hull.simplices[i] for i in simplices])
        )
        polygon = centred[vertices]
        # In-plane basis, to compute area and the support margin in 2D.
        helper = np.array([1.0, 0.0, 0.0])
        if abs(float(normal @ helper)) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        u = np.cross(normal, helper); u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        flat = polygon @ np.stack((u, v), -1)
        try:
            footprint = ConvexHull(flat)
            area = float(footprint.volume)          # 2D hull volume is area
            outline = flat[footprint.vertices]
        except (QhullError, ValueError):
            continue
        # Centre of mass is the cloud centroid, which is the origin here.
        com_2d = np.zeros(2)
        edge = np.roll(outline, -1, axis=0) - outline
        edge_normal = np.stack((edge[:, 1], -edge[:, 0]), -1)
        edge_normal /= np.clip(
            np.linalg.norm(edge_normal, axis=-1, keepdims=True), 1e-12, None,
        )
        signed = ((com_2d[None] - outline) * edge_normal).sum(-1)
        margin = float(min(signed.max(), (-signed).max())) / radius
        candidates.append({
            "normal": normal,
            "margin": margin,
            "area": area,
            "offset": abs(offset) / radius,
        })

    if not candidates:
        return []
    largest = max(c["area"] for c in candidates)
    candidates = [c for c in candidates
                  if c["area"] >= min_area_fraction * largest]
    candidates.sort(key=lambda c: c["margin"])

    # Merge near-duplicate downward directions.
    kept: list[dict] = []
    threshold = np.cos(np.radians(merge_degrees))
    for candidate in candidates:
        if any(float(candidate["normal"] @ other["normal"]) > threshold
               for other in kept):
            continue
        kept.append(candidate)

    down = np.array([0.0, 0.0, -1.0])
    for candidate in kept:
        candidate["rotation"] = _rotation_taking(candidate["normal"], down)
        candidate["area"] = candidate["area"] / largest
        candidate["stable"] = bool(candidate["margin"] < 0.0)
    return kept


def tilt_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between the directions two rotations send world-down to, in degrees.

    Heading-invariant by construction: this compares WHICH WAY IS DOWN in the body
    frame and ignores spin about the vertical, so it is the right distance for
    labelling a resting configuration when heading is not predictable.
    """
    down = np.array([0.0, 0.0, -1.0])
    first = down @ a.T
    second = down @ b.T
    cosine = float(np.clip(first @ second, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))
