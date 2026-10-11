#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from .core import CHANNELS, decode, make_targets, sample_x0


DEG = 180 / math.pi


def repeat(source, samples):
    size = len(source["token"])
    return {key: value[:, None].expand(size, samples, *value.shape[1:]).reshape(
        size * samples, *value.shape[1:]
    ) for key, value in source.items()}


@torch.no_grad()
def evaluate(model, data, mean, scale, condition_mean, condition_scale, abar, args, device):
    model.eval()
    totals = {key: 0.0 for key in (
        "best_rotation", "committed_rotation", "com_rmse", "invalid",
        "floating", "rest_speed", "rest_angular", "valid_sample",
        "joint_sample", "spike",
    )}
    count = 0
    generator = torch.Generator(device=device).manual_seed(1042)
    for start in range(0, len(data["token"]), args.eval_batch):
        source = {key: value[start:start + args.eval_batch].to(device) for key, value in data.items()}
        size = len(source["token"])
        batch = repeat(source, args.samples)
        condition = (batch["condition"] - condition_mean) / condition_scale
        clean = sample_x0(model, abar, condition, (size * args.samples, args.frames, CHANNELS), generator)
        token = clean * scale + mean
        com, rotation, clearance = decode(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"],
        )
        com = com.reshape(size, args.samples, args.frames, 3)
        rotation = rotation.reshape(size, args.samples, args.frames, 3, 3)
        clearance = clearance.reshape(size, args.samples, args.frames)
        valid = source["valid"][:, None]
        error = rotation_geodesic(rotation, source["rotation"][:, None]) * DEG
        per_sample = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        totals["best_rotation"] += float(per_sample.min(1).values.sum())
        totals["committed_rotation"] += float(per_sample[:, 0].sum())
        com_error = torch.linalg.vector_norm(com[:, 0] - source["com"], dim=-1)
        totals["com_rmse"] += float(torch.sqrt(
            (com_error.square() * source["valid"]).sum(-1) / source["valid"].sum(-1).clamp_min(1)
        ).sum())
        invalid = (clearance < -1e-6).any(-1)
        totals["invalid"] += float(invalid.float().mean(1).sum())
        totals["valid_sample"] += float((~invalid).any(1).sum())
        contact = source["physics_contact"][:, None] & valid
        floating = ((clearance > 0.02) & contact).sum(-1) / contact.sum(-1).clamp_min(1)
        totals["floating"] += float(floating.mean(1).sum())
        previous = torch.cat((
            source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
            com[:, :, :-1],
        ), 2)
        speed = torch.linalg.vector_norm(com - previous, dim=-1) / source["radius"][:, None, None]
        step_angle = torch.zeros_like(speed)
        step_angle[:, :, 0] = rotation_geodesic(
            source["observed_rotation"][:, None], rotation[:, :, 0]
        ) * DEG
        step_angle[:, :, 1:] = rotation_geodesic(rotation[:, :, 1:], rotation[:, :, :-1]) * DEG
        rest = source["physics_rest"][:, None] & valid
        rest_speed = (speed * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        rest_angular = (step_angle * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        totals["rest_speed"] += float(rest_speed.mean(1).sum())
        totals["rest_angular"] += float(rest_angular.mean(1).sum())
        joint = (~invalid) & (floating <= 0.1) & (rest_speed <= 0.02)
        totals["joint_sample"] += float(joint.any(1).sum())
        truth_step = rotation_geodesic(source["rotation"][:, 1:], source["rotation"][:, :-1]) * DEG
        totals["spike"] += float((step_angle[:, 0].amax(-1) /
                                  truth_step.amax(-1).clamp_min(1e-3) > 3).sum())
        count += size
    model.train()
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--pretrained", default="runs/diffusion_rigid_trace_v1/kubric_se3_full_rngfixed.pt")
    parser.add_argument("--resume", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--check-every", type=int, default=1000)
    parser.add_argument("--trajectory-weight", type=float, default=0.1)
    parser.add_argument("--contact-weight", type=float, default=0.1)
    parser.add_argument("--com-weight", type=float, default=1.0)
    parser.add_argument("--rotation-weight", type=float, default=1.0)
    args = parser.parse_args()
    seed_all(42)
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = make_targets(stack(payload["train"], True))
    validation = make_targets(stack(payload["validation"], True))
    args.frames = train["token"].shape[1]
    mean = train["token"].mean((0, 1), keepdim=True).to(device)
    scale = train["token"].std((0, 1), keepdim=True).clamp_min(1e-3).to(device)
    condition_mean = train["condition"].mean(0, keepdim=True).to(device)
    condition_scale = train["condition"].std(0, keepdim=True).clamp_min(1e-3).to(device)
    model = TemporalDenoiser(CHANNELS, train["condition"].shape[-1], args.frames).to(device)
    pretrained = torch.load(args.pretrained, map_location=device, weights_only=False)
    model.load_state_dict(pretrained["model"], strict=True)
    if args.resume:
        resumed = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    _, abar = cosine_schedule(args.diffusion_steps, device)
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, started = [], time.time()
    running = {key: 0.0 for key in ("loss", "x0", "trajectory", "contact")}
    for step_index in range(1, args.steps + 1):
        index = torch.randint(len(train["token"]), (args.batch,), generator=index_generator)
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean = (batch["token"] - mean) / scale
        condition = (batch["condition"] - condition_mean) / condition_scale
        step = torch.randint(args.diffusion_steps, (args.batch,), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(noisy, step, condition).clamp(-6, 6)
        x0_loss = (prediction - clean).square().mean()
        token = prediction * scale + mean
        com, rotation, clearance = decode(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"],
        )
        valid = batch["valid"].to(com.dtype)
        com_error = (com - batch["com"]) / batch["radius"][:, None, None]
        trajectory = ((args.com_weight * com_error.square().sum(-1) +
                       args.rotation_weight * rotation_geodesic(
                           rotation, batch["rotation"]
                       ).square()) * valid).sum()
        trajectory = trajectory / valid.sum().clamp_min(1)
        contact = batch["physics_contact"] & batch["valid"]
        contact_loss = ((clearance / 0.02).square() * contact).sum() / contact.sum().clamp_min(1)
        loss = x0_loss + args.trajectory_weight * trajectory + args.contact_weight * contact_loss
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        for key, value in {"loss": loss, "x0": x0_loss, "trajectory": trajectory,
                           "contact": contact_loss}.items():
            running[key] += float(value.detach())
        if step_index % args.check_every == 0:
            metrics = evaluate(model, validation, mean, scale, condition_mean,
                               condition_scale, abar, args, device)
            metrics.update({f"train_{key}": value / args.check_every for key, value in running.items()})
            metrics.update(step=step_index, elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics); print(json.dumps(metrics), flush=True)
            checkpoint = {"model": model.state_dict(), "curve": curve, "args": vars(args),
                          "token_mean": mean.cpu(), "token_scale": scale.cpu(),
                          "condition_mean": condition_mean.cpu(), "condition_scale": condition_scale.cpu()}
            torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
            output.write_text(json.dumps({"probe": "kubric_clearance_diffusion_v1",
                              "curve": curve, "final": curve[-1], "sealed_test_used": False}, indent=2) + "\n")
            running = {key: 0.0 for key in running}
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
