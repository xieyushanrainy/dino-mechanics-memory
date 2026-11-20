#!/usr/bin/env python3
"""Export representative K5b Kubric rollouts for the official point viewer."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.core import (
    TemporalDenoiser,
    cosine_schedule,
    sample_ddpm,
)
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from experiments.kubric_multiobject_v1.kubric_data import KUBRIC_DT, KubricObjects

from .core import decode, make_targets, sample_x0
from .train import repeat


def parse_rows(value: str) -> list[int]:
    rows = [int(item) for item in value.split(",") if item.strip()]
    if len(rows) != 5 or len(set(rows)) != 5:
        raise argparse.ArgumentTypeError("--rows must contain five distinct indices")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--base", default="runs/diffusion_rigid_trace_v1/kubric_se3_full_rngfixed.pt")
    parser.add_argument("--motion", default="runs/kubric_clearance_diffusion_v1/K2_clearance_3000_step2500.pt")
    parser.add_argument("--dataset", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--output", default="exports/kubric_clearance_diffusion_v1/official")
    parser.add_argument("--rows", type=parse_rows, default=parse_rows("45,190,432,790,1125"))
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    all_validation = make_targets(stack(payload["validation"], True))
    rows = args.rows
    data = {key: value[rows] for key, value in all_validation.items()}
    frames = data["token"].shape[1]

    base_state = torch.load(args.base, map_location=device, weights_only=False)
    base = TemporalDenoiser(6, data["condition"].shape[-1], frames).to(device)
    base.load_state_dict(base_state["model"])
    base.eval()
    motion_state = torch.load(args.motion, map_location=device, weights_only=False)
    motion = TemporalDenoiser(6, data["condition"].shape[-1], frames).to(device)
    motion.load_state_dict(motion_state["model"])
    motion.eval()

    source = KubricObjects(
        args.dataset, "validation", observed_frames=2,
        predict_from=payload["predict_from"], limit=0,
    )
    selected = [source[index] for index in rows]
    for index, sample in zip(rows, selected):
        cached = payload["validation"][index]
        if sample["asset"] != cached["asset"] or str(sample["scene"]) != str(cached["scene"]):
            raise RuntimeError(f"dataset/cache mismatch at validation row {index}")

    batch = repeat({key: value.to(device) for key, value in data.items()}, args.samples)
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        condition = ((batch["condition"] - base_state["condition_mean"].to(device))
                     / base_state["condition_scale"].to(device))
        base_clean = sample_ddpm(
            base, condition, (len(rows) * args.samples, frames, 6), 30, generator,
        )
        base_token = (base_clean * base_state["token_scale"].to(device)
                      + base_state["token_mean"].to(device) + batch["prior_token"])
        motion_condition = ((batch["condition"] - motion_state["condition_mean"].to(device))
                            / motion_state["condition_scale"].to(device))
        motion_clean = sample_x0(
            motion, abar, motion_condition,
            (len(rows) * args.samples, frames, 6), generator,
        )
        motion_token = (motion_clean * motion_state["token_scale"].to(device)
                        + motion_state["token_mean"].to(device))
        token = torch.cat((base_token[..., 3:6], motion_token[..., 3:5], motion_token[..., 5:6]), -1)
        com, rotation, clearance = decode(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"],
        )

    count = len(rows)
    com = com.reshape(count, args.samples, frames, 3).cpu()
    rotation = rotation.reshape(count, args.samples, frames, 3, 3).cpu()
    clearance = clearance.reshape(count, args.samples, frames).cpu()
    truth_rotation = data["rotation"][:, None]
    valid = data["valid"][:, None]
    rotation_error = rotation_geodesic(rotation, truth_rotation) * 180 / math.pi
    rotation_error = (rotation_error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    previous = torch.cat((data["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
                          com[:, :, :-1]), 2)
    speed = torch.linalg.vector_norm(com - previous, dim=-1) / data["radius"][:, None, None]
    tail = max(1, frames // 4)
    # This selector uses predictions alone: prefer a supported and stationary tail.
    predicted_score = clearance[:, :, -tail:].mean(-1) + 5.0 * speed[:, :, -tail:].mean(-1)
    predicted_best = predicted_score.argmin(1)
    oracle_best = rotation_error.argmin(1)

    output_root = Path(args.output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for local_index, (row, sample) in enumerate(zip(rows, selected)):
        active = sample["input_mask"].nonzero().flatten()
        point_ids = active[torch.linspace(0, len(active) - 1, 512).round().long()]
        prefix = torch.stack((sample["x0"][point_ids], sample["x1"][point_ids]))
        truth = sample["target"][:, point_ids]
        reference = data["physics_reference"][local_index]

        def reconstruct(sample_index: int) -> torch.Tensor:
            future = (com[local_index, sample_index, :, None]
                      + torch.einsum("ni,tij->tnj", reference, rotation[local_index, sample_index]))
            return torch.cat((prefix, future), 0)

        chosen = [0, int(predicted_best[local_index]), int(oracle_best[local_index])]
        trajectories = torch.stack((
            torch.cat((prefix, truth), 0),
            reconstruct(chosen[0]),
            reconstruct(chosen[1]),
            reconstruct(chosen[2]),
        ))
        directory = output_root / f"example_{local_index + 1:02d}_row_{row:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        trajectory_file = directory / "trajectory.npz"
        np.savez_compressed(
            trajectory_file,
            point_positions=trajectories.numpy().astype(np.float32, copy=False),
            point_active=np.ones(trajectories.shape[:-1], dtype=bool),
            times=np.arange(trajectories.shape[1], dtype=np.float32) * KUBRIC_DT,
        )
        metadata = {
            "save_fps": 12,
            "coordinate_system": {"floor_z_m": 0.0, "up_axis": "+Z", "units": "metres"},
            "boundary_conditions": {"floor_z_m": 0.0, "physical_colliders": ["floor"]},
        }
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        # The delivered side-by-side compares truth with the prediction-only
        # selector.  Frame that pair identically; the oracle arm may travel much
        # farther and should not make the diagnostic point clouds unreadable.
        comparison = trajectories[[0, 2]]
        lower = comparison.amin((0, 1, 2))
        upper = comparison.amax((0, 1, 2))
        camera_target = 0.5 * (lower + upper)
        camera_scale = max(float((upper - lower).max()), 0.25)
        record = {
            "example": local_index + 1,
            "validation_row": row,
            "asset": sample["asset"],
            "scene": str(sample["scene"]),
            "trajectory": str(trajectory_file),
            "labels": ["ground_truth", "committed_sample_1", "predicted_tail_selector", "oracle_rotation_best_of_8"],
            "sample_indices": [None, chosen[0], chosen[1], chosen[2]],
            "rotation_error_degrees": [None] + [float(rotation_error[local_index, item]) for item in chosen],
            "mean_clearance_radius": [None] + [float(clearance[local_index, item].mean()) for item in chosen],
            "tail_speed_radius_per_frame": [None] + [float(speed[local_index, item, -tail:].mean()) for item in chosen],
            "minimum_point_z": [float(trajectories[item].min(dim=1).values[:, 2].min()) for item in range(4)],
            "camera_target": [float(value) for value in camera_target],
            "camera_scale": camera_scale,
            "sealed_test_used": False,
        }
        (directory / "trajectory.npz.json").write_text(json.dumps(record, indent=2) + "\n")
        summary.append(record)

    (output_root / "summary.json").write_text(json.dumps({
        "format": "render_trajectory_video_direct_input_v1",
        "model": "K5b: frozen base rotation + K2 tangential/clearance diffusion",
        "selection": (
            "five evenly spaced rows from the deterministic contact-visible subset: "
            "ground-truth contact >= 50%, rest >= 10%, and COM travel <= 3 radii; "
            "visual-diagnostic selection only"
        ),
        "seed": args.seed,
        "samples": args.samples,
        "examples": summary,
    }, indent=2) + "\n")
    print(json.dumps({"output": str(output_root), "examples": summary}, indent=2))


if __name__ == "__main__":
    main()
