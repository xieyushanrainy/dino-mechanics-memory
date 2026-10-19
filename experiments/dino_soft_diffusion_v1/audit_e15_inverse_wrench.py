#!/usr/bin/env python3
"""E15a: test identifiability of centre-of-pressure targets from motion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull, QhullError

from .train_joint import prepare_joint
from .train_patch_wrench_generation import angular_change


def project_to_hull(points: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, bool]:
    if len(points) == 0:
        return np.zeros(2), float("inf"), False
    if len(points) < 3:
        distance = np.linalg.norm(points - target, axis=-1)
        index = int(distance.argmin())
        return points[index], float(distance[index]), False
    try:
        polygon = points[ConvexHull(points).vertices]
    except QhullError:
        distance = np.linalg.norm(points - target, axis=-1)
        index = int(distance.argmin())
        return points[index], float(distance[index]), False
    edge = np.roll(polygon, -1, axis=0) - polygon
    cross = edge[:, 0] * (target[None, 1] - polygon[:, 1]) - edge[:, 1] * (target[None, 0] - polygon[:, 0])
    inside = bool(np.all(cross >= -1e-7) or np.all(cross <= 1e-7))
    if inside:
        return target, 0., True
    denominator = np.maximum((edge * edge).sum(-1), 1e-12)
    fraction = np.clip(((target[None] - polygon) * edge).sum(-1) / denominator, 0, 1)
    projection = polygon + fraction[:, None] * edge
    distance = np.linalg.norm(projection - target, axis=-1)
    index = int(distance.argmin())
    return projection[index], float(distance[index]), False


def summarize(value) -> dict:
    value = np.asarray(value, dtype=float); value = value[np.isfinite(value)]
    if not len(value):
        return {"n": 0, "mean": None, "median": None, "p90": None}
    return {
        "n": int(len(value)), "mean": float(value.mean()),
        "median": float(np.median(value)), "p90": float(np.quantile(value, .9)),
    }


def audit(rows, candidate_gap=.08, minimum_impulse=2e-3) -> dict:
    data = prepare_joint(rows)
    reference = data["point_reference"].float(); radius = data["radius"].float().clamp_min(1e-6)
    local = reference[:, None] + data["deformation"].float()
    relative = torch.einsum("btni,btij->btnj", local, data["rotation"].float())
    world = data["com"][:, :, None] + radius[:, None, None, None] * relative
    point_valid = data["point_valid"][:, None] & data["target_point_valid"]
    floor = data["physics_boundary_point"][:, 0, 2].float()
    gap = ((world[..., 2] - floor[:, None, None]) / radius[:, None, None]).masked_fill(~point_valid, torch.inf)
    minimum = gap.amin(-1)
    active = data["physics_contact"].bool() & data["valid"].bool() & (minimum <= .05)
    candidate = point_valid & (gap <= minimum[..., None] + candidate_gap) & active[..., None]

    com = data["com"].float() / radius[:, None, None]
    acceleration = com[:, 2:] - 2 * com[:, 1:-1] + com[:, :-2]
    centre_active = active[:, 1:-1]; centre_valid = data["valid"][:, 1:-1]
    gravity = []
    for episode in range(len(rows)):
        airborne = (~centre_active[episode]) & centre_valid[episode]
        sample = acceleration[episode, airborne]
        gravity.append(sample.median(0).values if len(sample) else acceleration[episode].median(0).values)
    gravity = torch.stack(gravity)
    impulse = acceleration - gravity[:, None]
    impulse[..., 2].clamp_min_(0)

    r = relative[:, 1:-1]
    eye = torch.eye(3)[None, None, None]
    inertia = (
        (r.square().sum(-1)[..., None, None] * eye - r[..., :, None] * r[..., None, :])
        * point_valid[:, 1:-1, :, None, None]
    ).sum(2) / point_valid[:, 1:-1].sum(-1).clamp_min(1)[..., None, None]
    target_torque = torch.einsum("btij,btj->bti", inertia, angular_change(data["rotation"].float()))

    metrics = {key: [] for key in (
        "candidate_count", "cop_outside_distance", "cop_step", "uniform_torque_residual",
        "projected_torque_residual", "projected_torque_explained", "parallel_torque_fraction",
        "pressure_entropy", "pressure_effective_points",
    )}
    inside = reliable = total_active = 0
    previous = {}
    cohort = {"soft": {"reliable": 0, "inside": 0}, "rigid": {"reliable": 0, "inside": 0}}
    for episode, row in enumerate(rows):
        family = "soft" if row["family"] == "soft_body" else "rigid"
        for centre in range(centre_active.shape[1]):
            if not centre_active[episode, centre]:
                continue
            total_active += 1; frame = centre + 1
            points = relative[episode, frame, candidate[episode, frame]].numpy()
            metrics["candidate_count"].append(len(points))
            j = impulse[episode, centre].numpy(); tau = target_torque[episode, centre].numpy()
            norm2 = float(j @ j)
            if len(points) < 3 or norm2 < minimum_impulse ** 2 or j[2] < minimum_impulse:
                continue
            reliable += 1; cohort[family]["reliable"] += 1
            # r x J = tau identifies r perpendicular to J. The plane-height
            # constraint selects the remaining component parallel to J.
            base = np.cross(j, tau) / max(norm2, 1e-8)
            plane_z = float(np.median(points[:, 2]))
            centre_target = base + ((plane_z - base[2]) / j[2]) * j
            projected_xy, distance, is_inside = project_to_hull(points[:, :2], centre_target[:2])
            projected = np.array([projected_xy[0], projected_xy[1], plane_z])
            inside += int(is_inside); cohort[family]["inside"] += int(is_inside)
            metrics["cop_outside_distance"].append(distance)
            if episode in previous:
                metrics["cop_step"].append(float(np.linalg.norm(projected_xy - previous[episode])))
            previous[episode] = projected_xy

            uniform = points.mean(0)
            uniform_residual = np.linalg.norm(np.cross(uniform, j) - tau) / max(np.linalg.norm(tau), 1e-6)
            projected_residual = np.linalg.norm(np.cross(projected, j) - tau) / max(np.linalg.norm(tau), 1e-6)
            metrics["uniform_torque_residual"].append(float(min(uniform_residual, 10)))
            metrics["projected_torque_residual"].append(float(min(projected_residual, 10)))
            metrics["projected_torque_explained"].append(float(np.clip(1 - projected_residual, -1, 1)))
            metrics["parallel_torque_fraction"].append(float(abs(tau @ j) / max(np.linalg.norm(tau)*np.linalg.norm(j), 1e-8)))

            distance2 = ((points[:, :2] - projected_xy[None]) ** 2).sum(-1)
            weight = np.exp(-distance2 / .02); weight /= max(weight.sum(), 1e-12)
            entropy = -(weight * np.log(np.maximum(weight, 1e-12))).sum()
            metrics["pressure_entropy"].append(float(entropy))
            metrics["pressure_effective_points"].append(float(np.exp(entropy)))

    return {
        "episodes": len(rows), "active_contact_frames": total_active,
        "reliable_wrench_frames": reliable,
        "reliable_fraction_of_active": reliable / max(total_active, 1),
        "cop_inside_candidate_hull_fraction": inside / max(reliable, 1),
        "by_family": {
            name: {**value, "inside_fraction": value["inside"] / max(value["reliable"], 1)}
            for name, value in cohort.items()
        },
        **{key: summarize(value) for key, value in metrics.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E15a_inverse_wrench_audit.json")
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    report = {
        "experiment": "E15a_inverse_wrench_and_pressure_identifiability",
        "definitions": {
            "candidate": "valid surface point within 0.08 radii of the minimum floor gap",
            "reliable": "active contact with >=3 candidates and vertical/net impulse above 0.002 normalized units",
            "cop": "centre of pressure solving r cross impulse = angular momentum change, projected only for audit onto the candidate hull",
            "pressure_weights": "Gaussian pseudo-target around the projected centre; not used as ground-truth force",
        },
        "train": audit(payload["train"]), "validation": audit(payload["validation"]),
        "sealed_test_used": False,
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
