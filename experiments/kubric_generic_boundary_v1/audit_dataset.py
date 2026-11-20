#!/usr/bin/env python3
"""Audit boundary and object-interaction supervision in the local Kubric copy."""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from experiments.kubric_multiobject_v1.kubric_data import asset_split


def surface_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Minimum sampled surface distance without materialising an NxM matrix."""
    if len(a) > len(b):
        a, b = b, a
    return float(cKDTree(b).query(a, k=1, workers=1)[0].min())


def fraction(counter: Counter, key: str, denominator: int) -> float:
    return counter[key] / max(denominator, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--output", required=True)
    parser.add_argument("--predict-from", type=int, default=8)
    parser.add_argument("--contact-radius-fraction", type=float, default=0.10)
    parser.add_argument("--scenes", type=int, default=0)
    args = parser.parse_args()

    paths = sorted(glob.glob(f"{args.root}/*.h5"))
    if args.scenes:
        paths = paths[:args.scenes]
    split_counts = {split: Counter() for split in ("train", "validation")}
    split_rows = Counter()
    scenes_with_explicit_boundary = 0
    boundary_like_keys = Counter()
    object_counts, point_counts, future_pair_frame_fraction = [], [], []
    cross_split_contacts = Counter()

    for scene_index, path in enumerate(paths):
        with h5py.File(path) as handle:
            keys = list(handle.keys())
            for key in keys:
                if any(word in key.lower() for word in ("bound", "collider", "wall", "floor")):
                    boundary_like_keys[key] += 1
            scenes_with_explicit_boundary += int(bool([
                key for key in keys
                if any(word in key.lower() for word in ("bound", "collider", "wall", "floor"))
            ]))
            world = handle["coords_world"][:]
            local = handle["coords_local"][:]
            object_id = handle["object_id"][:]
            assets = [value.decode() if isinstance(value, bytes) else str(value)
                      for value in handle["object_asset_id"][:]]

        count = len(assets)
        object_counts.append(count)
        points = [int((object_id == index).sum()) for index in range(count)]
        point_counts.extend(points)
        radii = []
        for index in range(count):
            shape = local[object_id == index]
            radii.append(float(np.linalg.norm(shape - shape.mean(0), axis=-1).max()))

        first_observed = args.predict_from - 2
        frames = range(first_observed, world.shape[0])
        pair_contact = np.zeros((world.shape[0], count, count), dtype=bool)
        for left in range(count):
            for right in range(left + 1, count):
                threshold = args.contact_radius_fraction * min(radii[left], radii[right])
                for frame in frames:
                    gap = surface_gap(
                        world[frame, object_id == left], world[frame, object_id == right],
                    )
                    pair_contact[frame, left, right] = gap <= threshold
                    pair_contact[frame, right, left] = gap <= threshold

        future_pair_frame_fraction.append(float(
            pair_contact[args.predict_from:].any((1, 2)).mean()
        ))
        for target in range(count):
            split = asset_split(assets[target])
            if split not in split_counts or points[target] < 96:
                continue
            split_rows[split] += 1
            stats = split_counts[split]
            target_world = world[:, object_id == target]
            floor = target_world[:, :, 2].min(1) <= 0.02 * max(radii[target], 1e-6)
            future_floor = floor[args.predict_from:]
            future_pair = pair_contact[args.predict_from:, target]
            observed_pair = pair_contact[first_observed:args.predict_from, target]
            pair_any = bool(future_pair.any())
            floor_any = bool(future_floor.any())
            stats["floor_contact"] += floor_any
            stats["object_contact"] += pair_any
            stats["floor_and_object"] += floor_any and pair_any
            stats["floor_only"] += floor_any and not pair_any
            stats["object_only"] += pair_any and not floor_any
            stats["no_contact"] += not floor_any and not pair_any
            stats["future_object_contact_not_observed"] += pair_any and not observed_pair.any()
            stats["object_contact_frames"] += int(future_pair.any(1).sum())
            stats["future_frames"] += len(future_pair)
            neighbours = future_pair.any(0)
            stats[f"distinct_contact_neighbours_{int(neighbours.sum())}"] += 1
            simultaneous = future_pair.sum(1)
            stats["multi_neighbour_same_frame"] += bool((simultaneous >= 2).any())
            if pair_any:
                neighbour_splits = {
                    asset_split(assets[index]) for index in np.flatnonzero(neighbours)
                }
                cross_split_contacts[f"{split}_target_contacts_{'_'.join(sorted(neighbour_splits))}"] += 1

        if (scene_index + 1) % 100 == 0:
            print(f"{scene_index + 1}/{len(paths)} scenes", flush=True)

    report = {
        "probe": "kubric_generic_boundary_dataset_audit_v1",
        "scenes": len(paths),
        "objects_per_scene": {
            "minimum": int(np.min(object_counts)),
            "median": float(np.median(object_counts)),
            "mean": float(np.mean(object_counts)),
            "maximum": int(np.max(object_counts)),
        },
        "points_per_object": {
            "minimum": int(np.min(point_counts)),
            "median": float(np.median(point_counts)),
            "mean": float(np.mean(point_counts)),
            "maximum": int(np.max(point_counts)),
        },
        "explicit_boundary_scenes": scenes_with_explicit_boundary,
        "boundary_like_dataset_keys": dict(boundary_like_keys),
        "implicit_boundary_inference": "horizontal floor at z=0 only",
        "scene_fraction_with_future_object_contact": float(
            np.mean(np.asarray(future_pair_frame_fraction) > 0)
        ),
        "mean_future_scene_frame_fraction_with_object_contact": float(
            np.mean(future_pair_frame_fraction)
        ),
        "target_splits": {},
        "cross_split_contact_context": dict(cross_split_contacts),
        "contact_definition": {
            "object_object": "sampled surface gap <= 0.10 * min(object radii)",
            "floor": "minimum point z <= 0.02 * target radius",
            "prediction_frames": [args.predict_from, 23],
            "sealed_test_targets_loaded": False,
        },
    }
    for split, stats in split_counts.items():
        total = split_rows[split]
        report["target_splits"][split] = {
            "targets": total,
            "floor_contact_fraction": fraction(stats, "floor_contact", total),
            "object_contact_fraction": fraction(stats, "object_contact", total),
            "floor_and_object_fraction": fraction(stats, "floor_and_object", total),
            "floor_only_fraction": fraction(stats, "floor_only", total),
            "object_only_fraction": fraction(stats, "object_only", total),
            "no_contact_fraction": fraction(stats, "no_contact", total),
            "future_object_contact_not_observed_fraction": fraction(
                stats, "future_object_contact_not_observed", total
            ),
            "object_contact_frame_fraction": fraction(
                stats, "object_contact_frames", stats["future_frames"]
            ),
            "multi_neighbour_same_frame_fraction": fraction(
                stats, "multi_neighbour_same_frame", total
            ),
            "distinct_contact_neighbour_histogram": {
                key.removeprefix("distinct_contact_neighbours_"): value
                for key, value in sorted(stats.items())
                if key.startswith("distinct_contact_neighbours_")
            },
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
