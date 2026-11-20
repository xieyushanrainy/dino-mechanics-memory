#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""Compare E13-selected contact geometry, COM height, and flights with GT."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull, QhullError

from .audit_e12a_physics_selector import ranker_scores
from .audit_e13c_dissipative_selector import choose
from .contact_model import ContactDeformationAutoencoder
from .graph_model import ContactGraphRefiner, multiscale_knn
from .train_contact_latent_diffusion import decode_pose
from .train_coupled_generation import decode_deformation
from .train_joint import prepare_joint
from .train_path import normalized_dino


def rotation_distance(left, right):
    relative = left.T @ right
    cosine = np.clip((np.trace(relative) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(cosine)))


def close_contact_holes(contact, maximum=2):
    result = contact.copy(); frames = len(result); start = 0
    while start < frames:
        if result[start]:
            start += 1; continue
        end = start
        while end < frames and not result[end]:
            end += 1
        if start and end < frames and end - start <= maximum:
            result[start:end] = True
        start = end
    return result


def hull_area(points):
    if len(points) < 3:
        return 0.0
    try:
        return float(ConvexHull(points).volume)
    except QhullError:
        return 0.0


def episode_metrics(world, com, rotation, point_valid, frame_valid, radius, floor,
                    patch_tolerance=0.03):
    world = world[frame_valid]; com = com[frame_valid]; rotation = rotation[frame_valid]
    point_valid = point_valid[frame_valid]
    gap = (world[..., 2] - floor) / max(radius, 1e-6)
    gap = np.where(point_valid, gap, np.inf)
    minimum = gap.min(-1)
    contact = minimum <= 0.05
    com_height = (com[:, 2] - floor) / max(radius, 1e-6)
    support_height = com_height - minimum
    patch_fraction, patch_area, pivot_offset, patch_count = [], [], [], []
    for frame in range(len(world)):
        patch = point_valid[frame] & (gap[frame] <= minimum[frame] + patch_tolerance)
        count = int(patch.sum()); patch_count.append(count)
        patch_fraction.append(count / max(int(point_valid[frame].sum()), 1))
        xy = (world[frame, patch, :2] - com[frame, None, :2]) / max(radius, 1e-6)
        patch_area.append(hull_area(xy))
        pivot_offset.append(float(np.linalg.norm(xy.mean(0))) if count else np.nan)
    patch_fraction = np.asarray(patch_fraction); patch_area = np.asarray(patch_area)
    pivot_offset = np.asarray(pivot_offset); patch_count = np.asarray(patch_count)
    late = np.arange(len(world)) >= max(0, len(world) - 8)
    late_contact = late & contact
    small_limit = max(4, int(np.ceil(0.05 * point_valid.shape[-1])))

    first_contact = int(np.flatnonzero(contact)[0]) if contact.any() else None
    closed = close_contact_holes(contact)
    flights = []
    index = 0
    while index < len(closed):
        if closed[index]:
            index += 1; continue
        end = index
        while end < len(closed) and not closed[end]:
            end += 1
        if first_contact is not None and index > first_contact and end - index >= 4:
            flights.append((index, end))
        index = end
    flight_flattening = [support_height[left] - support_height[right - 1] for left, right in flights]
    flight_rotation = [rotation_distance(rotation[left], rotation[right - 1]) for left, right in flights]
    flight_apex = [com_height[left:right].max() for left, right in flights]
    return {
        "late_contact": bool(late_contact.any()),
        "late_patch_fraction": float(patch_fraction[late_contact].mean()) if late_contact.any() else np.nan,
        "late_patch_area": float(patch_area[late_contact].mean()) if late_contact.any() else np.nan,
        "late_pivot_offset": float(pivot_offset[late_contact].mean()) if late_contact.any() else np.nan,
        "late_small_patch_rate": float((patch_count[late_contact] <= small_limit).mean()) if late_contact.any() else np.nan,
        "late_com_height": float(com_height[late].mean()),
        "late_support_height": float(support_height[late].mean()),
        "late_contact_com_height": float(com_height[late_contact].mean()) if late_contact.any() else np.nan,
        "late_contact_support_height": float(support_height[late_contact].mean()) if late_contact.any() else np.nan,
        "post_contact_com_drop": (float(com_height[first_contact] - com_height[late].mean()) if first_contact is not None else np.nan),
        "contact_support_drop": (float(support_height[first_contact] - support_height[late_contact].mean()) if first_contact is not None and late_contact.any() else np.nan),
        "flight_count": len(flights),
        "flight_flattening": float(np.mean(flight_flattening)) if flights else np.nan,
        "flight_rotation_deg": float(np.mean(flight_rotation)) if flights else np.nan,
        "flight_apex_height": float(np.mean(flight_apex)) if flights else np.nan,
    }


def summarize(rows, key):
    value = np.asarray([row[key] for row in rows], dtype=float)
    value = value[np.isfinite(value)]
    return {
        "n": int(len(value)), "mean": float(value.mean()) if len(value) else None,
        "median": float(np.median(value)) if len(value) else None,
    }


def paired_difference(gt, model, key, seed=1315, samples=5000):
    left = np.asarray([row[key] for row in gt], dtype=float)
    right = np.asarray([row[key] for row in model], dtype=float)
    keep = np.isfinite(left) & np.isfinite(right); difference = right[keep] - left[keep]
    if not len(difference):
        return {"n": 0, "mean_model_minus_gt": None, "bootstrap_95_ci": None}
    rng = np.random.default_rng(seed)
    bootstrap = difference[rng.integers(0, len(difference), (samples, len(difference)))].mean(-1)
    return {
        "n": int(len(difference)), "mean_model_minus_gt": float(difference.mean()),
        "bootstrap_95_ci": [float(x) for x in np.quantile(bootstrap, [0.025, 0.975])],
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--candidates", default="runs/dino_soft_diffusion_v1/E13c_candidates.pt")
    parser.add_argument("--ranker", default="runs/dino_soft_diffusion_v1/E13c_admissible_ranker_best.pt")
    parser.add_argument("--joint", default="runs/dino_soft_diffusion_v1/E13a_dissipative_generation_best.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--graph", default="runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E13_contact_geometry_audit.json")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(); device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    raw = payload["validation"]; data = prepare_joint(raw)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    data = normalized_dino(data, path_state["dino_mean"], path_state["dino_scale"])
    short, long = multiscale_knn(data["point_reference"], data["point_valid"])
    data["graph_short"], data["graph_long"] = short, long
    cache = torch.load(args.candidates, map_location="cpu", weights_only=False)["validation"]
    ranker = torch.load(args.ranker, map_location="cpu", weights_only=False)
    selected = choose(ranker_scores(cache, ranker, device), cache)
    chosen = cache["candidate"][torch.arange(len(selected)), selected].float()

    state = torch.load(args.c1, map_location=device, weights_only=False)
    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    base = ContactDeformationAutoencoder(ae_state["latent_dim"]); base.load_state_dict(ae_state["model"])
    graph = ContactGraphRefiner(base).to(device); graph.load_state_dict(torch.load(args.graph, map_location="cpu", weights_only=False)["model"]); graph.eval()
    joint = torch.load(args.joint, map_location="cpu", weights_only=False)
    predicted_com, predicted_rotation, predicted_deformation = [], [], []
    for start in range(0, len(chosen), 16):
        batch = {key: value[start:start + 16].to(device) for key, value in data.items()}
        candidate = chosen[start:start + 16].to(device)
        path = candidate[..., :6]; sequence = candidate[..., 6:13]
        latent = candidate[..., 13:13 + joint["latent_dim"]]
        active, anchor, normal = sequence[..., 0], sequence[..., 1:4], sequence[..., 4:7]
        distance = torch.linalg.vector_norm(batch["point_reference"][:, None].float() - anchor[:, :, None], dim=-1)
        weight = torch.softmax((-distance.square() / 0.08).masked_fill(~batch["point_valid"][:, None], -1e4), -1)
        deformation = decode_deformation(
            graph, latent * joint["latent_scale"].to(device) + joint["latent_mean"].to(device),
            path, (sequence, weight, active, anchor, normal), batch,
            ae_state["deformation_scale"].to(device),
        )
        com, rotation = decode_pose(path, batch, state, torch.ones(len(path), device=device, dtype=torch.bool))
        predicted_com.append(com.cpu()); predicted_rotation.append(rotation.cpu()); predicted_deformation.append(deformation.cpu())
    predicted_com = torch.cat(predicted_com); predicted_rotation = torch.cat(predicted_rotation)
    predicted_deformation = torch.cat(predicted_deformation)

    reference = data["point_reference"].float(); radius = data["radius"].float()
    gt_world = data["com"][:, :, None] + torch.einsum(
        "btni,btij->btnj", (reference[:, None] + data["deformation"].float()) * radius[:, None, None, None], data["rotation"].float(),
    )
    model_world = predicted_com[:, :, None] + torch.einsum(
        "btni,btij->btnj", (reference[:, None] + predicted_deformation) * radius[:, None, None, None], predicted_rotation,
    )
    point_valid = data["target_point_valid"] & data["point_valid"][:, None]
    floor = data["physics_boundary_point"][:, 0, 2]
    by_source = {"ground_truth": [], "E13a_E13c": []}
    cohorts = []
    for index in range(len(raw)):
        common = (point_valid[index].numpy(), data["valid"][index].numpy(), float(radius[index]), float(floor[index]))
        by_source["ground_truth"].append(episode_metrics(
            gt_world[index].numpy(), data["com"][index].numpy(), data["rotation"][index].numpy(), *common,
        ))
        by_source["E13a_E13c"].append(episode_metrics(
            model_world[index].numpy(), predicted_com[index].numpy(), predicted_rotation[index].numpy(), *common,
        ))
        cohorts.append("soft" if raw[index]["family"] == "soft_body" else "rigid")

    keys = [
        "late_patch_fraction", "late_patch_area", "late_pivot_offset", "late_small_patch_rate",
        "late_com_height", "late_support_height", "late_contact_com_height",
        "late_contact_support_height", "post_contact_com_drop", "contact_support_drop",
        "flight_flattening", "flight_rotation_deg", "flight_apex_height",
    ]
    report = {
        "experiment": "E13_selected_contact_geometry_vs_ground_truth",
        "definitions": {
            "late": "final 8 valid frames",
            "contact": "minimum deformed point gap <= 0.05 object radii",
            "patch": "valid points within 0.03 radii of the frame minimum",
            "small_patch": "at most max(4 points, 5% of sampled points)",
            "patch_area": "convex-hull area of patch XY points divided by radius squared",
            "pivot_offset": "distance from COM projection to patch centroid divided by radius",
            "flight": "post-contact non-contact run of at least 4 frames after closing <=2-frame contact holes",
            "flight_flattening": "start minus end COM-to-lowest-point vertical extent; positive means a lower-profile orientation",
        },
        "validation_episodes": len(raw), "soft_episodes": cohorts.count("soft"), "rigid_episodes": cohorts.count("rigid"),
        "oracle_assisted_inference": False, "test_split_used": False,
        "results": {},
    }
    for cohort in ("all", "soft", "rigid"):
        indices = [i for i, value in enumerate(cohorts) if cohort == "all" or value == cohort]
        gt = [by_source["ground_truth"][i] for i in indices]
        model = [by_source["E13a_E13c"][i] for i in indices]
        report["results"][cohort] = {
            "late_contact_episode_rate": {
                "ground_truth": float(np.mean([row["late_contact"] for row in gt])),
                "E13a_E13c": float(np.mean([row["late_contact"] for row in model])),
            },
            **{key: {
                "ground_truth": summarize(gt, key), "E13a_E13c": summarize(model, key),
                "paired": paired_difference(gt, model, key),
            } for key in keys},
        }
    report["patch_tolerance_sensitivity"] = {}
    for tolerance in (0.01, 0.02, 0.03, 0.05):
        gt_rows, model_rows = [], []
        for index in range(len(raw)):
            common = (
                point_valid[index].numpy(), data["valid"][index].numpy(),
                float(radius[index]), float(floor[index]), tolerance,
            )
            gt_rows.append(episode_metrics(
                gt_world[index].numpy(), data["com"][index].numpy(),
                data["rotation"][index].numpy(), *common,
            ))
            model_rows.append(episode_metrics(
                model_world[index].numpy(), predicted_com[index].numpy(),
                predicted_rotation[index].numpy(), *common,
            ))
        report["patch_tolerance_sensitivity"][str(tolerance)] = {
            key: {
                "ground_truth": summarize(gt_rows, key),
                "E13a_E13c": summarize(model_rows, key),
                "paired": paired_difference(gt_rows, model_rows, key),
            }
            for key in ("late_patch_fraction", "late_patch_area", "late_pivot_offset")
        }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
