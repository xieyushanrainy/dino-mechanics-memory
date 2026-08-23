#!/usr/bin/env python3
"""Print compact validation diagnostics for the fresh joint soft SE(3) expert."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic, rotation_matrix_to_vector
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import point_plane_distance
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS
from dino_mechanics_memory.material_routed_contact import DEDICATED_SOFT_ROOTS
from dino_mechanics_memory.model import centered_reference, reconstruct_positions
from dino_mechanics_memory.training import build_shared_modules, load_v5_stage
from dino_mechanics_memory.unified_contact_corrector import UnifiedSE3ContactCorrectorV3


def dedicated_soft_manifest(manifest):
    value = dict(manifest)
    value["splits"] = dict(manifest["splits"])
    for split in ("train", "validation", "test"):
        value["splits"][split] = [
            row for row in manifest["splits"][split]
            if row["cohort"] == "soft_inclusive"
            and {source["source_root"] for source in row["environments"].values()} <= DEDICATED_SOFT_ROOTS
        ]
    return value


def mean(values):
    return sum(values) / max(len(values), 1)


def omega(rotation):
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    return rotation_matrix_to_vector(relative)


def trajectory_metrics(position, com, rotation, batch, targets, radius, observed_com):
    mask = batch["target_mask"]
    frame_valid = mask.any(2)
    target_com = (batch["target"] * mask[..., None]).sum(2) / mask.sum(2, keepdim=True).clamp_min(1)
    com_error = (torch.linalg.vector_norm(com - target_com, dim=-1) / radius[:, None])
    com_error = (com_error * frame_valid).sum() / frame_valid.sum().clamp_min(1)
    point_error = torch.linalg.vector_norm(position - batch["target"], dim=-1) / radius[:, None, None]
    point_error = (point_error * mask).sum() / mask.sum().clamp_min(1)

    boundaries = {key: batch[key] for key in BOUNDARY_KEYS}
    target_distance = point_plane_distance(
        batch["target"], boundaries["boundary_point"], boundaries["boundary_normal"],
    )
    valid_boundary = mask[..., None] & boundaries["boundary_mask"][:, None, None]
    point_minimum = target_distance.masked_fill(~valid_boundary, torch.inf).amin(2)
    target_minimum, closest_plane = point_minimum.min(-1)
    contact = target_minimum <= 0.02 * radius[:, None]
    occurred = contact.long().cumsum(1).gt(0) & frame_valid
    normal = torch.nn.functional.normalize(boundaries["boundary_normal"], dim=-1, eps=1e-8)
    selected_normal = torch.gather(
        normal[:, None].expand(-1, batch["target"].shape[1], -1, -1), 2,
        closest_plane[..., None, None].expand(-1, -1, 1, 3),
    ).squeeze(2)
    target_previous = torch.cat((observed_com[:, None], target_com[:, :-1]), 1)
    predicted_previous = torch.cat((observed_com[:, None], com[:, :-1]), 1)
    target_velocity = (target_com - target_previous) / radius[:, None, None]
    predicted_velocity = (com - predicted_previous) / radius[:, None, None]
    target_normal_velocity = (target_velocity * selected_normal).sum(-1)
    predicted_normal_velocity = (predicted_velocity * selected_normal).sum(-1)
    rebound = occurred & (target_normal_velocity > 0.005)
    rebound_velocity_error = (
        (predicted_normal_velocity - target_normal_velocity).abs() * rebound
    ).sum() / rebound.sum().clamp_min(1)

    has_contact = contact.any(1)
    contact_index = contact.to(torch.int64).argmax(1)
    index = torch.arange(com.shape[0], device=com.device)
    contact_normal = selected_normal[index, contact_index]
    target_relative = target_com - target_com[index, contact_index][:, None]
    predicted_relative = com - com[index, contact_index][:, None]
    target_height = (target_relative * contact_normal[:, None]).sum(-1).masked_fill(~occurred, -torch.inf).amax(1)
    predicted_height = (predicted_relative * contact_normal[:, None]).sum(-1).masked_fill(~occurred, -torch.inf).amax(1)
    target_height = torch.where(has_contact, target_height, torch.zeros_like(target_height))
    predicted_height = torch.where(has_contact, predicted_height, torch.zeros_like(predicted_height))
    apex_error = ((predicted_height - target_height).abs() / radius * has_contact).sum() / has_contact.sum().clamp_min(1)
    apex_ratio = (
        predicted_height / target_height.clamp_min(0.005 * radius) * has_contact
    ).sum() / has_contact.sum().clamp_min(1)

    rotation_valid = targets.valid_rotation & frame_valid & occurred
    rotation_error = rotation_geodesic(rotation, targets.rotation) * 180 / torch.pi
    rotation_degrees = (rotation_error * rotation_valid).sum() / rotation_valid.sum().clamp_min(1)
    predicted_omega, target_omega = omega(rotation), omega(targets.rotation)
    pair_valid = rotation_valid[:, 1:] & rotation_valid[:, :-1]
    angular_velocity_error = (
        torch.linalg.vector_norm(predicted_omega - target_omega, dim=-1) * pair_valid
    ).sum() / pair_valid.sum().clamp_min(1)
    predicted_path = (torch.linalg.vector_norm(predicted_omega, dim=-1) * pair_valid).sum()
    target_path = (torch.linalg.vector_norm(target_omega, dim=-1) * pair_valid).sum()
    angular_path_ratio = predicted_path / target_path.clamp_min(1e-6)

    predicted_distance = point_plane_distance(
        position, boundaries["boundary_point"], boundaries["boundary_normal"],
    ).masked_fill(~valid_boundary, torch.inf).amin((2, 3)) / radius[:, None]
    false_floating = ((predicted_distance > 0.05) & contact).sum() / contact.sum().clamp_min(1)
    penetration = (torch.relu(-predicted_distance).square() * frame_valid).sum() / frame_valid.sum().clamp_min(1)
    return {
        "com_error": float(com_error), "point_error": float(point_error),
        "rotation_degrees": float(rotation_degrees),
        "angular_velocity_error": float(angular_velocity_error),
        "angular_path_ratio": float(angular_path_ratio),
        "rebound_velocity_error": float(rebound_velocity_error),
        "rebound_apex_error": float(apex_error), "rebound_apex_ratio": float(apex_ratio),
        "false_floating_rate": float(false_floating), "penetration": float(penetration),
        "contact_frames": int(contact.sum()), "rotation_frames": int(rotation_valid.sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/rigid_multiboundary_v2.json"))
    parser.add_argument("--config", type=Path, default=Path("config/rigid_multiboundary_v2.json"))
    parser.add_argument("--global-checkpoint", type=Path, default=Path("runs/official_rigid_multiboundary_v2/global/seed42/best.pt"))
    parser.add_argument("--soft-checkpoint", type=Path, default=Path("runs/material_routed_contact_dino_gate_v3/soft_joint_fresh/seed42/best.pt"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(); device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(args.config.read_text()))
    manifest = dedicated_soft_manifest(load_manifest(args.manifest))
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device); physical.eval()
    soft = UnifiedSE3ContactCorrectorV3(config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k).to(device)
    state = load_v5_stage(soft, args.soft_checkpoint, "soft_rebound_angular_joint_expert_fresh_v2", device); soft.eval()
    validation = dataset(args.dataset, manifest, "validation", families=("soft_body",), seed=state["seed"])
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    uid_values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with torch.inference_mode():
        for sample in validation:
            batch = {key: (value[None].to(device) if torch.is_tensor(value) else [value]) for key, value in sample.items()}
            baseline = physical(**model_inputs(batch))
            targets, _ = targets_and_stages(batch)
            shape, observed_com, radius = centered_reference(batch["x1"], batch["input_mask"])
            boundaries = {key: batch[key] for key in BOUNDARY_KEYS}
            corrected = soft(
                baseline.com, baseline.rotation, shape, baseline.physical_hidden,
                batch["input_mask"], radius, observed_com, **boundaries,
            )
            global_position = reconstruct_positions(
                baseline.com, baseline.rotation, shape,
                torch.zeros_like(baseline.canonical_displacement),
            )
            for mode, position, com, rotation in (
                ("global", global_position, baseline.com, baseline.rotation),
                ("soft_joint", corrected.position, corrected.com, corrected.rotation),
            ):
                values = trajectory_metrics(position, com, rotation, batch, targets, radius, observed_com)
                for name, value in values.items():
                    grouped[sample["environment"]][mode][name].append(value)
                    uid_values[sample["uid"]][mode][name].append(value)
    def summarize(source):
        return {mode: {name: mean(values) for name, values in metrics.items()} for mode, metrics in source.items()}
    environments = {environment: summarize(values) for environment, values in sorted(grouped.items())}
    combined_source = defaultdict(lambda: defaultdict(list))
    for values in grouped.values():
        for mode, metrics in values.items():
            for name, samples in metrics.items(): combined_source[mode][name].extend(samples)
    per_uid = {}
    for uid, modes in sorted(uid_values.items()):
        global_path = mean(modes["global"]["angular_path_ratio"])
        corrected_path = mean(modes["soft_joint"]["angular_path_ratio"])
        per_uid[uid] = {
            "global_angular_path_ratio": global_path,
            "soft_joint_angular_path_ratio": corrected_path,
            "angular_path_ratio_delta": corrected_path - global_path,
            "soft_joint_rotation_degrees": mean(modes["soft_joint"]["rotation_degrees"]),
        }
    history_path = args.soft_checkpoint.parent / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    report = {
        "contract": "soft_joint_se3_validation_diagnostic_v1",
        "sealed_test_used": False, "checkpoint": str(args.soft_checkpoint),
        "checkpoint_validation": state.get("validation"),
        "training": {
            "epochs_recorded": len(history),
            "baseline": next((row["validation"] for row in history if row["epoch"] == 0), None),
            "best_epoch": min(history, key=lambda row: row["validation"])["epoch"] if history else None,
            "best_validation": min((row["validation"] for row in history), default=None),
        },
        "environments": environments, "combined": summarize(combined_source),
        "per_uid_angular": per_uid,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
