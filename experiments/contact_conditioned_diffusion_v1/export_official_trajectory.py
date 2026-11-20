#!/usr/bin/env python3
"""Export clearance-diffusion rollouts to the official trajectory renderer."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.data import dataset, load_manifest
from dino_mechanics_memory.model import centered_reference
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, decode_increments
from experiments.diffusion_rigid_trace_v1.train_kubric import stack

from .core import ContextDenoiser, sample_context_ddim
from .train_pose import (
    MultiClearanceDenoiser,
    SplitClearanceDenoiser,
    apply_multi_plane_clearance,
    apply_single_plane_clearance,
    geometry_minimum,
    prepare,
    prepare_multi,
)

DEG = 180.0 / torch.pi


def load_model(checkpoint, data, mode, device):
    args = checkpoint["report"]["args"]
    frames = data["token"].shape[1]
    pose = TemporalDenoiser(6, data["condition"].shape[-1], frames,
                            args["width"], args["blocks"])
    if mode == "single":
        clearance = ContextDenoiser(
            1, data["condition"].shape[-1], frames,
            max(64, args["width"] // 2), max(3, args["blocks"] // 2),
            contact_channels=13, use_boundary_attention=True,
        )
        model = SplitClearanceDenoiser(pose, clearance)
    else:
        clearance = ContextDenoiser(
            6, data["condition"].shape[-1], frames,
            max(64, args["width"] // 2), max(3, args["blocks"] // 2),
            contact_channels=12, use_boundary_attention=True,
        )
        model = MultiClearanceDenoiser(pose, clearance)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def infer(data, checkpoint, model, row, mode, samples, device):
    batch = {key: value[row:row + 1].to(device) for key, value in data.items()}
    frames = data["token"].shape[1]
    condition = (batch["condition"] - checkpoint["condition_mean"].to(device))
    condition = condition / checkpoint["condition_scale"].to(device)
    condition = condition.expand(samples, -1)
    planes = batch["boundary_token"].expand(samples, -1, -1)
    masks = batch["boundary_mask"].expand(samples, -1)
    if mode == "single":
        contact = batch["contact_token"].expand(samples, -1, -1)
    else:
        contact = batch["multi_contact_token"].expand(samples, -1, -1)
    generator = torch.Generator(device=device).manual_seed(1042 + row)
    normalized = sample_context_ddim(
        model, condition, (samples, frames, model.channels),
        checkpoint["report"]["args"]["diffusion_steps"], generator,
        planes, masks, contact,
    )
    token = normalized * checkpoint["token_scale"].to(device) + checkpoint["token_mean"].to(device)
    pose_token = token[..., :6] + batch["prior_token"].expand(samples, -1, -1)
    raw_com, rotation = decode_increments(
        pose_token, batch["observed_rotation"].expand(samples, -1, -1),
        batch["observed_com"].expand(samples, -1), batch["radius"].expand(samples), True,
    )
    raw_com = raw_com[None]
    rotation = rotation[None]
    if mode == "single":
        desired = 2.0 * torch.sigmoid(token[..., 6])[None]
        labels = batch["clearance_label"][:, None].expand(-1, samples, -1)
        com = apply_single_plane_clearance(raw_com, rotation, desired, labels, batch)
    else:
        desired = (2.0 * torch.sigmoid(token[..., 6:]))[None]
        selected = batch["clearance_plane_mask"][:, None].expand(-1, samples, -1)
        com = apply_multi_plane_clearance(raw_com, rotation, desired, selected, batch)

    raw_plane, raw_minimum = geometry_minimum(raw_com, rotation, batch)
    raw_penetration = torch.relu(-raw_minimum).amax(-1)[0]
    plane, minimum = geometry_minimum(com, rotation, batch)
    penetration = torch.relu(-minimum).amax(-1)[0]
    invalid = penetration > 0.01
    valid = batch["valid"][:, None]
    contact_truth = batch["physics_contact"][:, None] & valid
    floating = (((minimum > 0.02) & contact_truth).sum(-1)
                / contact_truth.sum(-1).clamp_min(1))[0]
    plane_contact_miss = None
    if mode == "multi":
        gt_multi = (batch["multi_contact_token"] > 0)[:, None] & valid[..., None]
        plane_contact_miss = (
            ((plane > 0.02) & gt_multi).sum((-1, -2))
            / gt_multi.sum((-1, -2)).clamp_min(1)
        )[0]
        raw_plane_contact_miss = (
            ((raw_plane > 0.02) & gt_multi).sum((-1, -2))
            / gt_multi.sum((-1, -2)).clamp_min(1)
        )[0]
    else:
        raw_plane_contact_miss = None
    previous = torch.cat((batch["observed_com"][:, None, None].expand(-1, samples, -1, -1),
                          com[:, :, :-1]), 2)
    speed = torch.linalg.vector_norm(com - previous, dim=-1) / batch["radius"][:, None, None]
    rest = batch["physics_rest"][:, None] & valid
    rest_speed = ((speed * rest).sum(-1) / rest.sum(-1).clamp_min(1))[0]
    rotation_error = (
        rotation_geodesic(rotation, batch["rotation"][:, None]) * DEG * valid
    ).sum(-1)[0] / valid.sum(-1)[0].clamp_min(1)
    contact_failure = plane_contact_miss if plane_contact_miss is not None else floating
    joint = (~invalid) & (contact_failure <= 0.1) & (rest_speed <= 0.02)
    score = 100 * invalid.float() + 10 * floating + 10 * rest_speed + rotation_error / 180
    if bool(joint.any()):
        score = score.masked_fill(~joint, torch.inf)
    best = int(score.argmin())
    metrics = []
    for index in range(samples):
        metrics.append({
            "sample": index,
            "rotation_degrees": float(rotation_error[index]),
            "raw_max_penetration_radius": float(raw_penetration[index]),
            "max_penetration_radius": float(penetration[index]),
            "false_floating": float(floating[index]),
            "active_plane_contact_miss": (
                float(plane_contact_miss[index]) if plane_contact_miss is not None else None
            ),
            "raw_active_plane_contact_miss": (
                float(raw_plane_contact_miss[index])
                if raw_plane_contact_miss is not None else None
            ),
            "rest_speed": float(rest_speed[index]),
            "joint_plausible": bool(joint[index]),
        })
    return raw_com[0].cpu(), com[0].cpu(), rotation[0].cpu(), best, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=("single", "multi"), required=True)
    parser.add_argument("--row", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    base = stack(payload["validation"], True)
    data = prepare(base, True, True) if args.mode == "single" else prepare_multi(base)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = load_model(checkpoint, data, args.mode, device)
    raw_com, com, rotation, best, metrics = infer(
        data, checkpoint, model, args.row, args.mode, args.samples, device
    )

    cached = payload["validation"][args.row]
    source = dataset(args.dataset, load_manifest(args.manifest), "validation",
                     families=("rigid",), seed=42)
    matches = [index for index, row in enumerate(source.rows)
               if row["episode_id"] == cached["scene"]]
    if len(matches) != 1:
        raise RuntimeError(f"expected one source row for {cached['scene']}, found {len(matches)}")
    source_row = source.rows[matches[0]]
    sample = source[matches[0]]
    reference, _, _ = centered_reference(sample["x1"][None], sample["input_mask"][None])
    reference = reference[0]

    def reconstruct(path_com, path_rotation):
        return path_com[:, None] + torch.einsum("ni,tij->tnj", reference, path_rotation)

    futures = (
        sample["target"],
        reconstruct(raw_com[best], rotation[best]),
        reconstruct(com[0], rotation[0]),
        reconstruct(com[best], rotation[best]),
    )
    prefix = torch.stack((sample["x0"], sample["x1"]))
    trajectories = torch.stack([torch.cat((prefix, future), 0) for future in futures])
    active = torch.cat((sample["input_mask"][None].expand(2, -1), sample["target_mask"]), 0)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        point_positions=trajectories.numpy().astype(np.float32, copy=False),
        point_active=active[None].expand(4, -1, -1).numpy(),
        times=np.arange(trajectories.shape[1], dtype=np.float32) * float(sample["dt"]),
    )
    metadata = Path(args.dataset) / source_row["source_root"] / source_row["metadata"]
    shutil.copy2(metadata, output.parent / "metadata.json")
    provenance = {
        "format": "render_trajectory_video_direct_input_v1",
        "dataset": "realistic_rigid_v3", "split": "validation",
        "row": args.row, "uid": cached["asset"], "episode_id": cached["scene"],
        "environment": sample["environment"], "source_rollout": int(source_row["rollout"]),
        "checkpoint": str(Path(args.checkpoint).resolve()), "mode": args.mode,
        "labels": ["ground_truth", "raw_se3_same_latent", "clearance_sample_1",
                   "clearance_oracle_best_of_8"],
        "oracle_index": best, "sample_metrics": metrics,
        "shape": list(trajectories.shape), "sealed_test_used": False,
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"trajectory": str(output), **provenance}, indent=2))


if __name__ == "__main__":
    main()
