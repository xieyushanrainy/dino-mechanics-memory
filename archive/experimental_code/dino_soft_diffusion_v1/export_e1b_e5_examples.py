#!/usr/bin/env python3
# Archived visualisation helper; not part of the supported E15d entry point.
"""Export renderer-ready validation examples from the selected E1b + E5 model.

The generated trajectories contain two rollouts: ground truth and the first
unguided diffusion sample.  Contact, material class, and the recorded future
are not inputs to model inference.  Ground truth is included only as a visual
reference after sampling.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like
from experiments.realistic_box_support_diffusion_v1.core import decode_boundary_chart

from .joint_model import JointPathDeformationDiffusion, sample_joint
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_joint import prepare_joint
from .train_path import condition, normalized_dino


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = "199,14,136,0"


def parse_rows(value: str) -> list[int]:
    rows = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("--rows must contain distinct validation indices")
    return rows


def select(data: dict[str, torch.Tensor], rows: list[int], device: torch.device) -> dict:
    index = torch.tensor(rows)
    return {key: value[index].to(device) for key, value in data.items()}


def amplitude(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask[..., None].to(value.dtype)
    return torch.sqrt(
        (value.square() * weight).sum((1, 2, 3))
        / (weight.sum((1, 2, 3)).clamp_min(1) * 3)
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--checkpoint", default="runs/dino_soft_diffusion_v1/E5_pose_geometry_condition_best.pt")
    parser.add_argument("--output", default="exports/dino_soft_diffusion_v1/E1b_E5_examples")
    parser.add_argument("--rows", type=parse_rows, default=parse_rows(DEFAULT_ROWS))
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    raw_validation = payload["validation"]
    if max(args.rows) >= len(raw_validation):
        raise ValueError(f"validation row out of range; cache has {len(raw_validation)} rows")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validation = prepare_joint(raw_validation)
    validation = normalized_dino(validation, checkpoint["dino_mean"], checkpoint["dino_scale"])
    batch = select(validation, args.rows, device)

    c1_state = torch.load(args.c1, map_location=device, weights_only=False)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    frames = batch["token"].shape[1]
    condition_dim = batch["condition"].shape[-1] + 5
    base = load_c1(c1_state, condition_dim, frames, device)
    path = ProtectedDinoPathDenoiser(
        base, 6, condition_dim, batch["dino_global"].shape[-1], frames,
    ).to(device)
    path.load_state_dict(path_state["model"])
    model = JointPathDeformationDiffusion(
        path, condition_dim,
        clean_path_condition=bool(checkpoint.get("clean_path_condition", False)),
        geometry_condition=bool(checkpoint.get("geometry_condition", False)),
        token_mean=c1_state["token_mean"].to(device),
        token_scale=c1_state["token_scale"].to(device),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    plan = null_plan_like(batch["support_condition"])
    cond = condition(batch, c1_state, device, plan)
    inputs = {
        "condition": cond,
        "plane_token": batch["plane_features"],
        "plane_mask": batch["physics_boundary_mask"],
        "dino_global": batch["dino_global"],
        "point_reference": batch["point_reference"],
        "point_dino": batch["point_dino"],
        "point_valid": batch["point_valid"],
        "observed_com": batch["observed_com"],
        "observed_rotation": batch["observed_rotation"],
        "radius": batch["radius"],
        "physics_reference": batch["physics_reference"],
        "boundary_point": batch["physics_boundary_point"],
        "boundary_normal": batch["physics_boundary_normal"],
        "boundary_mask": batch["physics_boundary_mask"],
    }
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    path_token, deformation_token = sample_joint(
        model, abar, inputs,
        (len(args.rows), frames, 6),
        (len(args.rows), frames, batch["point_reference"].shape[1], 3),
        generator,
    )
    token = path_token * c1_state["token_scale"].to(device) + c1_state["token_mean"].to(device)
    com, rotation, _ = decode_boundary_chart(
        token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
        batch["physics_reference"], batch["physics_boundary_point"],
        batch["physics_boundary_normal"], batch["physics_boundary_mask"],
    )
    predicted_deformation = deformation_token * checkpoint["deformation_scale"].to(device)
    canonical = batch["point_reference"][:, None] * batch["radius"][:, None, None, None]
    predicted = com[:, :, None] + torch.einsum(
        "btni,btij->btnj",
        canonical + predicted_deformation * batch["radius"][:, None, None, None], rotation,
    )
    truth = batch["com"][:, :, None] + torch.einsum(
        "btni,btij->btnj",
        canonical + batch["deformation"] * batch["radius"][:, None, None, None],
        batch["rotation"],
    )
    observed = batch["observed_com"][:, None] + torch.einsum(
        "bni,bij->bnj", canonical[:, 0], batch["observed_rotation"],
    )
    prefix = observed[:, None].expand(-1, 2, -1, -1)
    point_mask = batch["target_point_valid"] & batch["point_valid"][:, None]
    pred_amp = amplitude(predicted_deformation, point_mask)
    truth_amp = amplitude(batch["deformation"], point_mask)
    weight = point_mask[..., None].to(predicted_deformation.dtype)
    dot = (predicted_deformation * batch["deformation"] * weight).sum((1, 2, 3))
    norm = torch.sqrt(
        (predicted_deformation.square() * weight).sum((1, 2, 3))
        * (batch["deformation"].square() * weight).sum((1, 2, 3))
    ).clamp_min(1e-8)
    direction = dot / norm

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json").read_text())
    manifest_rows = {row["uid"]: row for row in manifest["splits"]["validation"]}
    records = []
    for local, row_index in enumerate(args.rows):
        cached = raw_validation[row_index]
        uid = cached["asset"]
        rollout = int(str(cached["scene"]).rsplit("_", 1)[-1])
        source = manifest_rows[uid]["environments"]["floor"]
        directory = output / f"example_{local + 1:02d}_{uid}_rollout_{rollout:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        trajectories = torch.stack((
            torch.cat((prefix[local], truth[local]), 0),
            torch.cat((prefix[local], predicted[local]), 0),
        )).cpu().float()
        active = torch.cat((
            batch["point_valid"][local, None].expand(2, -1),
            point_mask[local],
        ), 0)
        trajectory_path = directory / "trajectory.npz"
        np.savez_compressed(
            trajectory_path,
            point_positions=trajectories.numpy(),
            point_active=active[None].expand(2, -1, -1).cpu().numpy(),
            times=np.arange(trajectories.shape[1], dtype=np.float32) / 12.0,
        )
        bounds = trajectories.amin((0, 1, 2)), trajectories.amax((0, 1, 2))
        camera_target = 0.5 * (bounds[0] + bounds[1])
        camera_scale = max(float((bounds[1] - bounds[0]).max()), 0.25)
        record = {
            "example": local + 1,
            "validation_row": row_index,
            "uid": uid,
            "family": cached["family"],
            "rollout": rollout,
            "labels": ["ground_truth", "E1b_path_plus_E5_deformation_first_sample"],
            "trajectory": str(trajectory_path),
            "metadata": str((ROOT / "new_datasets" / source["source_root"] / source["metadata"]).resolve()),
            "glb": str((ROOT / "new_datasets/backupsoft/v4_resimulation_bundle_150/objects" / uid / "asset.glb").resolve()),
            "camera_target": [float(value) for value in camera_target],
            "camera_scale": camera_scale,
            "ground_truth_deformation_rms_radius": float(truth_amp[local]),
            "predicted_deformation_rms_radius": float(pred_amp[local]),
            "deformation_direction_cosine": float(direction[local]),
            "inference": "unguided joint reverse diffusion with null support plan",
            "oracle_material": False,
            "oracle_contact": False,
            "oracle_future": False,
            "posthoc_projection": False,
        }
        (directory / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)

    summary = {
        "model": "E1b path + E5 pose-geometry point deformation",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "path_checkpoint": str(Path(args.path).resolve()),
        "seed": args.seed,
        "selection": (
            "three soft validation episodes from distinct objects selected only for high "
            "ground-truth deformation amplitude, plus the first rigid validation episode"
        ),
        "oracle_assisted_inference": False,
        "posthoc_projection": False,
        "examples": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
