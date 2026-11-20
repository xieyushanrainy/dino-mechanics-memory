#!/usr/bin/env python3
"""Export deployable G7 validation rollouts for the official trajectory viewer."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.core import decode
from experiments.kubric_clearance_diffusion_v1.evaluate_support_chart import (
    kinematic_rest_mask,
    plurality_fallback_choice,
)
from experiments.kubric_clearance_diffusion_v1.support_core import decode_support_chart
from experiments.kubric_clearance_diffusion_v1.train import repeat
from experiments.kubric_multiobject_v1.kubric_data import KUBRIC_DT, KubricObjects
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import (
    enumerate_stable_poses,
)

from .evaluate_scene_adapter import sample_x0
from .model import (
    GenericColliderDenoiser,
    ProtectedContactTimingDenoiser,
    ProtectedRestMaskedTangentialDenoiser,
    ProtectedSceneResidualDenoiser,
    ProtectedTangentialSceneDenoiser,
    ProtectedTemporalSceneDenoiser,
)
from .train_scene_adapter import prepare


def parse_rows(value: str) -> list[int]:
    rows = [int(item) for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("--rows must contain distinct validation indices")
    return rows


def model_class(architecture: str):
    if architecture.startswith("protected_rest_masked_"):
        return ProtectedRestMaskedTangentialDenoiser
    if architecture.startswith("protected_tangential_"):
        return ProtectedTangentialSceneDenoiser
    if architecture.startswith("protected_contact_timing_"):
        return ProtectedContactTimingDenoiser
    if architecture.startswith("protected_temporal_"):
        return ProtectedTemporalSceneDenoiser
    if architecture.startswith("protected_"):
        return ProtectedSceneResidualDenoiser
    return GenericColliderDenoiser


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/kubric_generic_boundary_v1/G0_scene_cloud_cache.pt")
    parser.add_argument("--checkpoint", default="runs/kubric_generic_boundary_v1/G7_full_best.pt")
    parser.add_argument("--dataset", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--output", default="exports/kubric_generic_boundary_v1/G7_validation_examples")
    parser.add_argument("--rows", type=parse_rows, default=parse_rows("0,1,2,38,602"))
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--minimum-votes", type=int, default=4)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    full_validation = prepare(payload["validation"])
    if min(args.rows) < 0 or max(args.rows) >= len(full_validation["token"]):
        raise ValueError(f"validation row outside [0, {len(full_validation['token']) - 1}]")
    data = {key: value[args.rows] for key, value in full_validation.items()}
    frames = data["token"].shape[1]
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cls = model_class(state.get("architecture", ""))
    model = cls(6, data["condition"].shape[-1] + 5, frames).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    source = {key: value.to(device) for key, value in data.items()}
    if state.get("args", {}).get("disable_object_proxies", False):
        source["collider_mask"][:, 1:] = False
    batch = repeat(source, args.samples)
    base = ((batch["condition"] - state["condition_mean"].to(device))
            / state["condition_scale"].to(device))
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    count = len(args.rows)

    with torch.no_grad():
        null_plan = torch.zeros(count * args.samples, 5, device=device)
        null_plan[:, 4] = 1
        proposal = sample_x0(
            model, True, abar, torch.cat((base, null_plan), -1), batch,
            (count * args.samples, frames, 6), generator,
        )
        proposal_token = (proposal * state["token_scale"].to(device)
                          + state["token_mean"].to(device))
        proposal_com, proposal_rotation, proposal_clearance = decode(
            proposal_token, batch["observed_com"], batch["observed_rotation"],
            batch["radius"], batch["physics_reference"],
            batch["physics_boundary_point"], batch["physics_boundary_normal"],
        )
        grouped_rotation = proposal_rotation.reshape(
            count, args.samples, frames, 3, 3,
        )
        support_up = torch.zeros(count, args.samples, 3, device=device)
        support_face = torch.full(
            (count, args.samples), -1, dtype=torch.long, device=device,
        )
        for local in range(count):
            poses = [pose for pose in enumerate_stable_poses(
                data["physics_reference"][local].numpy()) if pose["stable"]]
            if not poses:
                support_up[local, :, 2] = 1
                continue
            candidates = torch.tensor(
                np.stack([-pose["normal"] for pose in poses]),
                device=device, dtype=proposal_rotation.dtype,
            )
            face = (grouped_rotation[local, :, -1, :, 2] @ candidates.T).argmax(-1)
            support_face[local] = face
            support_up[local] = candidates[face]
        support_up = support_up.reshape(count * args.samples, 3)
        proposal_rest = kinematic_rest_mask(
            proposal_com, proposal_rotation, proposal_clearance,
            batch["observed_com"], batch["observed_rotation"], batch["radius"],
            0.02, 2.0, 3,
        )
        plan = batch["support_condition"].clone()
        plan[..., :3] = support_up
        plan[..., 3] = proposal_rest.any(-1).to(plan.dtype)
        onset = torch.full(
            (len(plan),), frames - 1, device=device, dtype=torch.long,
        )
        active = proposal_rest.any(-1)
        onset[active] = proposal_rest[active].to(torch.int64).argmax(-1)
        plan[..., 4] = onset.to(plan.dtype) / max(frames - 1, 1)

        clean = sample_x0(
            model, True, abar, torch.cat((base, plan), -1), batch,
            (count * args.samples, frames, 6), generator,
        )
        token = clean * state["token_scale"].to(device) + state["token_mean"].to(device)
        raw_com, raw_rotation, raw_clearance = decode(
            token, batch["observed_com"], batch["observed_rotation"],
            batch["radius"], batch["physics_reference"],
            batch["physics_boundary_point"], batch["physics_boundary_normal"],
        )
        rest = kinematic_rest_mask(
            raw_com, raw_rotation, raw_clearance, batch["observed_com"],
            batch["observed_rotation"], batch["radius"], 0.02, 2.0, 3,
        )
        com, rotation, clearance = decode_support_chart(
            token, batch["observed_com"], batch["observed_rotation"],
            batch["radius"], batch["physics_reference"],
            batch["physics_boundary_point"], batch["physics_boundary_normal"],
            support_up, rest,
        )

    com = com.reshape(count, args.samples, frames, 3)
    rotation = rotation.reshape(count, args.samples, frames, 3, 3)
    clearance = clearance.reshape(count, args.samples, frames)
    rest = rest.reshape(count, args.samples, frames)
    previous = torch.cat((
        source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
        com[:, :, :-1],
    ), 2)
    speed = torch.linalg.vector_norm(com - previous, dim=-1) / source["radius"][:, None, None]
    angle = torch.zeros_like(speed)
    angle[:, :, 0] = rotation_geodesic(
        source["observed_rotation"][:, None], rotation[:, :, 0],
    ) * 180 / math.pi
    angle[:, :, 1:] = rotation_geodesic(
        rotation[:, :, 1:], rotation[:, :, :-1],
    ) * 180 / math.pi
    tail = max(1, frames // 4)
    score = (speed[..., -tail:].mean(-1) + angle[..., -tail:].mean(-1) / 180
             + clearance[..., -tail:].mean(-1) + 0.25 * angle.amax(-1) / 180)
    chosen, modes, votes, onset_bin = plurality_fallback_choice(
        rest.any(-1), support_face, rest, score, args.minimum_votes,
    )

    dataset = KubricObjects(
        args.dataset, "validation", observed_frames=2,
        predict_from=payload["predict_from"], limit=0,
    )
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for local, row in enumerate(args.rows):
        sample = dataset[row]
        cached = payload["validation"][row]
        if sample["asset"] != cached["asset"] or str(sample["scene"]) != str(cached["scene"]):
            raise RuntimeError(f"dataset/cache mismatch at validation row {row}")
        choice = int(chosen[local])
        active_points = sample["input_mask"].nonzero().flatten()
        point_ids = active_points[
            torch.linspace(0, len(active_points) - 1, 512).round().long()
        ]
        prefix = torch.stack((sample["x0"][point_ids], sample["x1"][point_ids]))
        truth = sample["target"][:, point_ids]
        reference = data["physics_reference"][local]
        prediction = (
            com[local, choice, :, None].cpu()
            + torch.einsum("ni,tij->tnj", reference, rotation[local, choice].cpu())
        )
        trajectories = torch.stack((
            torch.cat((prefix, truth), 0),
            torch.cat((prefix, prediction), 0),
        ))
        offset = 0.5 * (
            trajectories.amin((0, 1, 2))[:2] + trajectories.amax((0, 1, 2))[:2]
        )
        trajectories[..., :2] -= offset
        directory = output / f"example_{local + 1:02d}_row_{row:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "trajectory.npz",
            point_positions=trajectories.numpy().astype(np.float32, copy=False),
            point_active=np.ones(trajectories.shape[:-1], dtype=bool),
            times=np.arange(trajectories.shape[1], dtype=np.float32) * KUBRIC_DT,
        )
        (directory / "metadata.json").write_text(json.dumps({
            "save_fps": 12,
            "coordinate_system": {"floor_z_m": 0.0, "up_axis": "+Z", "units": "metres"},
            "boundary_conditions": {"floor_z_m": 0.0, "physical_colliders": ["floor"]},
        }, indent=2) + "\n")
        lower = trajectories.amin((0, 1, 2))
        upper = trajectories.amax((0, 1, 2))
        valid = data["valid"][local]
        rotation_error = rotation_geodesic(
            rotation[local, choice].cpu(), data["rotation"][local],
        ) * 180 / math.pi
        com_error = torch.linalg.vector_norm(
            com[local, choice].cpu() - data["com"][local], dim=-1,
        )
        record = {
            "validation_row": row,
            "asset": sample["asset"],
            "scene": str(sample["scene"]),
            "future_object_contact": bool(data["object_contact"][local].any()),
            "multi_neighbour_contact": bool((data["object_contact_neighbours"][local] >= 2).any()),
            "observed_scene_objects": int(data["scene_object_mask"][local].sum()),
            "sample_index": choice,
            "selection_mode": modes[local],
            "plurality_cluster_votes": int(votes[local]),
            "rest_onset_bin": int(onset_bin[local, choice]),
            "rotation_error_degrees": float((rotation_error * valid).sum() / valid.sum()),
            "com_rmse_metres": float(torch.sqrt((com_error.square() * valid).sum() / valid.sum())),
            "minimum_floor_clearance_radius": float(clearance[local, choice].min()),
            "camera_target": [float(x) for x in (lower + upper) / 2],
            "camera_scale": max(float((upper - lower).max()), 0.25),
            "visualization_xy_offset": [float(x) for x in offset],
            "oracle_assisted_inference": False,
            "sealed_test_used": False,
        }
        (directory / "trajectory.npz.json").write_text(json.dumps(record, indent=2) + "\n")
        summary.append(record)

    (output / "summary.json").write_text(json.dumps({
        "model": "G7 point-cloud-only multi-object residual diffusion",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "inference": "nearest_face_kinematic_onset_plurality_fallback",
        "samples": args.samples,
        "seed": args.seed,
        "oracle_assisted_inference": False,
        "sealed_test_used": False,
        "examples": summary,
    }, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
