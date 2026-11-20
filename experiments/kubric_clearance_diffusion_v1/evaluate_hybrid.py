#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule, sample_ddpm
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from .core import decode, make_targets, sample_x0
from .train import repeat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--base", default="runs/diffusion_rigid_trace_v1/kubric_se3_full_rngfixed.pt")
    parser.add_argument("--motion", default="runs/kubric_clearance_diffusion_v1/K3_trajectory_finetune_2000_step1500.pt")
    parser.add_argument("--tangent", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1042)
    args = parser.parse_args(); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    validation = make_targets(stack(payload["validation"], True)); frames = validation["token"].shape[1]
    base_state = torch.load(args.base, map_location=device, weights_only=False)
    base = TemporalDenoiser(6, validation["condition"].shape[-1], frames).to(device)
    base.load_state_dict(base_state["model"]); base.eval()
    motion_state = torch.load(args.motion, map_location=device, weights_only=False)
    motion = TemporalDenoiser(6, validation["condition"].shape[-1], frames).to(device)
    motion.load_state_dict(motion_state["model"]); motion.eval()
    tangent = tangent_state = None
    if args.tangent:
        tangent_state = torch.load(args.tangent, map_location=device, weights_only=False)
        tangent = TemporalDenoiser(2, validation["condition"].shape[-1], frames, width=128, blocks=4).to(device)
        tangent.load_state_dict(tangent_state["model"]); tangent.eval()
    _, abar = cosine_schedule(30, device)
    totals = {key: 0.0 for key in (
        "best_rotation", "committed_rotation", "com_rmse", "invalid", "floating",
        "rest_speed", "rest_angular", "joint_sample", "spike",
    )}; count = 0
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        for start in range(0, len(validation["token"]), args.eval_batch):
            source = {key: value[start:start + args.eval_batch].to(device) for key, value in validation.items()}
            size = len(source["token"]); batch = repeat(source, args.samples)
            condition = (batch["condition"] - base_state["condition_mean"].to(device)) / base_state["condition_scale"].to(device)
            base_clean = sample_ddpm(base, condition, (size * args.samples, frames, 6), 30, generator)
            base_token = base_clean * base_state["token_scale"].to(device) + base_state["token_mean"].to(device) + batch["prior_token"]
            motion_condition = (batch["condition"] - motion_state["condition_mean"].to(device)) / motion_state["condition_scale"].to(device)
            motion_clean = sample_x0(motion, abar, motion_condition, (size * args.samples, frames, 6), generator)
            motion_token = motion_clean * motion_state["token_scale"].to(device) + motion_state["token_mean"].to(device)
            tangent_token = motion_token[..., 3:5]
            if tangent is not None:
                tangent_clean = sample_x0(tangent, abar, motion_condition, (size * args.samples, frames, 2), generator)
                tangent_token = tangent_clean * tangent_state["scale"].to(device) + tangent_state["mean"].to(device)
            token = torch.cat((base_token[..., 3:6], tangent_token, motion_token[..., 5:6]), -1)
            com, rotation, clearance = decode(token, batch["observed_com"], batch["observed_rotation"],
                batch["radius"], batch["physics_reference"], batch["physics_boundary_point"], batch["physics_boundary_normal"])
            com = com.reshape(size, args.samples, frames, 3); rotation = rotation.reshape(size, args.samples, frames, 3, 3)
            clearance = clearance.reshape(size, args.samples, frames); valid = source["valid"][:, None]
            error = rotation_geodesic(rotation, source["rotation"][:, None]) * 180 / math.pi
            per = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
            totals["best_rotation"] += float(per.min(1).values.sum()); totals["committed_rotation"] += float(per[:, 0].sum())
            com_error = torch.linalg.vector_norm(com[:, 0] - source["com"], dim=-1)
            totals["com_rmse"] += float(torch.sqrt((com_error.square() * source["valid"]).sum(-1) / source["valid"].sum(-1).clamp_min(1)).sum())
            totals["invalid"] += float((clearance < -1e-6).any(-1).float().mean(1).sum())
            contact = source["physics_contact"][:, None] & valid
            floating = ((clearance > 0.02) & contact).sum(-1) / contact.sum(-1).clamp_min(1)
            totals["floating"] += float(floating.mean(1).sum())
            previous = torch.cat((source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1), com[:, :, :-1]), 2)
            speed = torch.linalg.vector_norm(com - previous, dim=-1) / source["radius"][:, None, None]
            angle = torch.zeros_like(speed); angle[:, :, 0] = rotation_geodesic(source["observed_rotation"][:, None], rotation[:, :, 0]) * 180 / math.pi
            angle[:, :, 1:] = rotation_geodesic(rotation[:, :, 1:], rotation[:, :, :-1]) * 180 / math.pi
            rest = source["physics_rest"][:, None] & valid
            rest_speed = (speed * rest).sum(-1) / rest.sum(-1).clamp_min(1); rest_angular = (angle * rest).sum(-1) / rest.sum(-1).clamp_min(1)
            totals["rest_speed"] += float(rest_speed.mean(1).sum()); totals["rest_angular"] += float(rest_angular.mean(1).sum())
            totals["joint_sample"] += float(((floating <= 0.1) & (rest_speed <= 0.02)).any(1).sum())
            truth_step = rotation_geodesic(source["rotation"][:, 1:], source["rotation"][:, :-1]) * 180 / math.pi
            totals["spike"] += float((angle[:, 0].amax(-1) / truth_step.amax(-1).clamp_min(1e-3) > 3).sum()); count += size
    result = {key: value / count for key, value in totals.items()}
    Path(args.output).write_text(json.dumps({"probe": "hybrid_rotation_clearance_v1", "final": result,
        "sealed_test_used": False, "base": args.base, "motion": args.motion,
        "seed": args.seed}, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__": main()
