#!/usr/bin/env python3
"""Attach observed-only generic collider tokens to the selected Kubric cache."""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.kubric_multiobject_v1.kubric_data import KubricObjects


TOKEN_DIM = 14
MAX_COLLIDERS = 10  # floor plus at most nine other MOVi-C objects
MAX_OBJECTS = 10
POINTS_PER_OBJECT = 96
POINT_DIM = 10


def object_token(target_centres, target_radius, other_centres, other_radius,
                 horizon=16):
    relative = other_centres[-1] - target_centres[-1]
    distance = max(float(np.linalg.norm(relative)), 1e-8)
    normal = -relative / distance  # outward normal of obstacle toward target
    target_velocity = target_centres[-1] - target_centres[-2]
    other_velocity = other_centres[-1] - other_centres[-2]
    relative_velocity = other_velocity - target_velocity
    gap = (distance - target_radius - other_radius) / max(target_radius, 1e-8)
    distance_rate = float(np.dot(relative / distance, relative_velocity))
    closing = max(-distance_rate / max(target_radius, 1e-8), 0.0)
    ttc = np.clip(gap / max(closing, 1e-6), 0, horizon) / horizon if closing else 1.0
    return np.concatenate((
        [0.0, 1.0], relative / target_radius, normal,
        relative_velocity / target_radius, [other_radius / target_radius, gap, ttc],
    )).astype(np.float32)


def plane_token(target_centres, target_points, target_radius, plane_point,
                plane_normal, plane_velocity=None, horizon=16):
    """Encode one admissible half-space ``(x - point) dot normal >= 0``."""
    plane_point = np.asarray(plane_point, dtype=np.float32)
    normal = np.asarray(plane_normal, dtype=np.float32)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-8)
    if plane_velocity is None:
        plane_velocity = np.zeros(3, dtype=np.float32)
    plane_velocity = np.asarray(plane_velocity, dtype=np.float32)
    target_velocity = target_centres[-1] - target_centres[-2]
    signed = (target_points[-1] - plane_point) @ normal
    gap = float(signed.min()) / max(target_radius, 1e-8)
    gap_rate = float(np.dot(target_velocity - plane_velocity, normal))
    closing = max(-gap_rate / max(target_radius, 1e-8), 0.0)
    ttc = np.clip(gap / max(closing, 1e-6), 0, horizon) / horizon if closing else 1.0
    relative_position = (plane_point - target_centres[-1]) / target_radius
    return np.concatenate((
        [1.0, 0.0], relative_position, normal,
        (plane_velocity - target_velocity) / target_radius, [0.0, gap, ttc],
    )).astype(np.float32)


def floor_token(target_centres, target_points, target_radius, horizon=16):
    return plane_token(
        target_centres, target_points, target_radius,
        plane_point=[0.0, 0.0, 0.0], plane_normal=[0.0, 0.0, 1.0],
        horizon=horizon,
    )


def radius(points: np.ndarray) -> float:
    return max(float(np.linalg.norm(points - points.mean(0), axis=-1).max()), 1e-8)


def nearest_gap(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) > len(b):
        a, b = b, a
    return float(cKDTree(b).query(a, k=1, workers=1)[0].min())


def scene_point_cloud(world, local, object_id, target, predict_from,
                      target_radius, points_per_object=POINTS_PER_OBJECT):
    """Observed multi-object cloud, grouped by object but otherwise unordered.

    Features are target-relative position at the last observation, velocity,
    object-centred rest geometry, and a target-indicator bit.  No future state,
    asset identity or contact label enters this representation.
    """
    count = int(object_id.max()) + 1
    points = np.zeros((MAX_OBJECTS, points_per_object, POINT_DIM), np.float32)
    point_mask = np.zeros((MAX_OBJECTS, points_per_object), bool)
    object_mask = np.zeros(MAX_OBJECTS, bool)
    target_points = world[predict_from - 1, object_id == target]
    target_centre = target_points.mean(0)
    for item in range(count):
        select = object_id == item
        indices = np.flatnonzero(select)
        take = indices[np.linspace(0, len(indices) - 1, points_per_object).round().astype(int)]
        current = world[predict_from - 1, take]
        previous = world[predict_from - 2, take]
        rest = local[take]
        rest = rest - rest.mean(0, keepdims=True)
        points[item] = np.concatenate((
            (current - target_centre) / target_radius,
            (current - previous) / target_radius,
            rest / target_radius,
            np.full((points_per_object, 1), float(item == target), np.float32),
        ), -1)
        point_mask[item] = True
        object_mask[item] = True
    return points, point_mask, object_mask


def augment(rows, pool, predict_from, label):
    if len(rows) != len(pool):
        raise RuntimeError(f"{label}: cache/dataset row mismatch {len(rows)} != {len(pool)}")
    current_path = None
    scene = None
    object_id = assets = world = local = centres = radii = None
    for position, (cached, indexed) in enumerate(zip(rows, pool.rows)):
        if indexed.path != current_path:
            if scene is not None:
                scene.close()
            scene = h5py.File(indexed.path)
            current_path = indexed.path
            object_id = scene["object_id"][:]
            assets = [value.decode() if isinstance(value, bytes) else str(value)
                      for value in scene["object_asset_id"][:]]
            world = scene["coords_world"][:]
            local = scene["coords_local"][:]
            count = len(assets)
            centres = np.stack([
                world[:, object_id == item].mean(1) for item in range(count)
            ])
            radii = [radius(local[object_id == item]) for item in range(count)]
        if cached["asset"] != indexed.asset or cached["asset"] != assets[indexed.object_index]:
            raise RuntimeError(f"{label}: alignment failure at row {position}")
        count = len(assets)
        target = indexed.object_index
        target_radius = float(cached["radius"])
        observed = centres[target, predict_from - 2:predict_from]
        target_points = world[predict_from - 2:predict_from, object_id == target]
        tokens = np.zeros((MAX_COLLIDERS, TOKEN_DIM), dtype=np.float32)
        mask = np.zeros(MAX_COLLIDERS, dtype=bool)
        tokens[0] = floor_token(observed, target_points, target_radius)
        mask[0] = True
        slot = 1
        for other in range(count):
            if other == target:
                continue
            tokens[slot] = object_token(
                observed, target_radius,
                centres[other, predict_from - 2:predict_from], radii[other],
            )
            mask[slot] = True
            slot += 1

        scene_points, scene_point_mask, scene_object_mask = scene_point_cloud(
            world, local, object_id, target, predict_from, target_radius,
        )

        contact = np.zeros(world.shape[0] - predict_from, dtype=bool)
        neighbours = np.zeros_like(contact, dtype=np.int16)
        for frame_index, frame in enumerate(range(predict_from, world.shape[0])):
            own = world[frame, object_id == target]
            for other in range(count):
                if other == target:
                    continue
                gap = nearest_gap(own, world[frame, object_id == other])
                threshold = 0.10 * min(radii[target], radii[other])
                if gap <= threshold:
                    contact[frame_index] = True
                    neighbours[frame_index] += 1
        cached.update({
            "collider_token": torch.from_numpy(tokens),
            "collider_mask": torch.from_numpy(mask),
            "scene_points": torch.from_numpy(scene_points),
            "scene_point_mask": torch.from_numpy(scene_point_mask),
            "scene_object_mask": torch.from_numpy(scene_object_mask),
            "object_contact": torch.from_numpy(contact),
            "object_contact_neighbours": torch.from_numpy(neighbours),
        })
        if (position + 1) % 500 == 0:
            print(f"{label} {position + 1}/{len(rows)}", flush=True)
    if scene is not None:
        scene.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    for split in ("train", "validation"):
        pool = KubricObjects(
            args.root, split, observed_frames=2,
            predict_from=payload["predict_from"], limit=0,
        )
        augment(payload[split], pool, payload["predict_from"], split)
    payload.update({
        "generic_collider_cache_version": 1,
        "generic_collider_token_dim": TOKEN_DIM,
        "generic_collider_max_tokens": MAX_COLLIDERS,
        "generic_scene_max_objects": MAX_OBJECTS,
        "generic_scene_points_per_object": POINTS_PER_OBJECT,
        "generic_scene_point_dim": POINT_DIM,
        "generic_scene_representation": "observed multi-object point clouds",
        "generic_collider_inputs": "observed_frames_only",
        "sealed_test_used": False,
    })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
