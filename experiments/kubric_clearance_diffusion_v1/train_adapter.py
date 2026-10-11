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
from experiments.diffusion_rigid_trace_v1.core import (
    TemporalDenoiser, cosine_schedule, decode_increments, sample_ddpm,
)
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from .core import decode, make_targets, sample_x0


DEG = 180 / math.pi


def repeat(source, samples):
    size = len(source["token"])
    return {key: value[:, None].expand(size, samples, *value.shape[1:]).reshape(
        size * samples, *value.shape[1:]
    ) for key, value in source.items()}


@torch.no_grad()
def evaluate(head, base, data, clearance_mean, clearance_scale, base_state,
             condition_mean, condition_scale, abar, args, device):
    head.eval(); base.eval()
    totals = {key: 0.0 for key in (
        "best_rotation", "committed_rotation", "com_rmse", "invalid", "floating",
        "rest_speed", "rest_angular", "joint_sample", "spike",
    )}
    count = 0
    generator = torch.Generator(device=device).manual_seed(1042)
    for start in range(0, len(data["token"]), args.eval_batch):
        source = {key: value[start:start + args.eval_batch].to(device) for key, value in data.items()}
        size = len(source["token"]); batch = repeat(source, args.samples)
        condition = (batch["condition"] - condition_mean) / condition_scale
        base_clean = sample_ddpm(
            base, condition, (size * args.samples, args.frames, 6),
            args.diffusion_steps, generator,
        )
        base_token = (
            base_clean * base_state["token_scale"].to(device)
            + base_state["token_mean"].to(device) + batch["prior_token"]
        )
        clearance_clean = sample_x0(
            head, abar, condition, (size * args.samples, args.frames, 1), generator
        )
        clearance_latent = clearance_clean * clearance_scale + clearance_mean
        tangent = base_token[..., :2]
        if args.active_com_calibration:
            base_com, _ = decode_increments(
                base_token, batch["observed_rotation"], batch["observed_com"],
                batch["radius"], True,
            )
            fraction = batch["physics_active_fraction"][:, None, None].clamp_min(1e-3)
            corrected_xy = base_com[..., :2] / fraction
            previous_xy = torch.cat((batch["observed_com"][:, None, :2], corrected_xy[:, :-1]), 1)
            tangent = (corrected_xy - previous_xy) / batch["radius"][:, None, None]
        token = torch.cat((base_token[..., 3:6], tangent, clearance_latent), -1)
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
        per = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        totals["best_rotation"] += float(per.min(1).values.sum())
        totals["committed_rotation"] += float(per[:, 0].sum())
        com_error = torch.linalg.vector_norm(com[:, 0] - source["com"], dim=-1)
        totals["com_rmse"] += float(torch.sqrt(
            (com_error.square() * source["valid"]).sum(-1) / source["valid"].sum(-1).clamp_min(1)
        ).sum())
        totals["invalid"] += float((clearance < -1e-6).any(-1).float().mean(1).sum())
        contact = source["physics_contact"][:, None] & valid
        floating = ((clearance > 0.02) & contact).sum(-1) / contact.sum(-1).clamp_min(1)
        totals["floating"] += float(floating.mean(1).sum())
        previous = torch.cat((source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1), com[:, :, :-1]), 2)
        speed = torch.linalg.vector_norm(com - previous, dim=-1) / source["radius"][:, None, None]
        angle = torch.zeros_like(speed)
        angle[:, :, 0] = rotation_geodesic(source["observed_rotation"][:, None], rotation[:, :, 0]) * DEG
        angle[:, :, 1:] = rotation_geodesic(rotation[:, :, 1:], rotation[:, :, :-1]) * DEG
        rest = source["physics_rest"][:, None] & valid
        rest_speed = (speed * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        rest_angular = (angle * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        totals["rest_speed"] += float(rest_speed.mean(1).sum())
        totals["rest_angular"] += float(rest_angular.mean(1).sum())
        totals["joint_sample"] += float(((floating <= 0.1) & (rest_speed <= 0.02)).any(1).sum())
        truth_step = rotation_geodesic(source["rotation"][:, 1:], source["rotation"][:, :-1]) * DEG
        totals["spike"] += float((angle[:, 0].amax(-1) / truth_step.amax(-1).clamp_min(1e-3) > 3).sum())
        count += size
    head.train()
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--base", default="runs/diffusion_rigid_trace_v1/kubric_se3_full_rngfixed.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--active-com-calibration", action="store_true")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=1000)
    parser.add_argument("--contact-weight", type=float, default=0.1)
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = make_targets(stack(payload["train"], True)); validation = make_targets(stack(payload["validation"], True))
    train["physics_active_fraction"] = torch.stack([
        row["physics_active_fraction"] for row in payload["train"]
    ])
    validation["physics_active_fraction"] = torch.stack([
        row["physics_active_fraction"] for row in payload["validation"]
    ])
    args.frames = train["token"].shape[1]
    base_state = torch.load(args.base, map_location=device, weights_only=False)
    base = TemporalDenoiser(6, train["condition"].shape[-1], args.frames).to(device)
    base.load_state_dict(base_state["model"], strict=True)
    for parameter in base.parameters(): parameter.requires_grad_(False)
    condition_mean = base_state["condition_mean"].to(device)
    condition_scale = base_state["condition_scale"].to(device)
    clearance = train["token"][..., 5:6]
    clearance_mean = clearance.mean((0, 1), keepdim=True).to(device)
    clearance_scale = clearance.std((0, 1), keepdim=True).clamp_min(1e-3).to(device)
    head = TemporalDenoiser(1, train["condition"].shape[-1], args.frames, width=128, blocks=4).to(device)
    if args.resume:
        resumed = torch.load(args.resume, map_location=device, weights_only=False)
        head.load_state_dict(resumed["model"], strict=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    _, abar = cosine_schedule(args.diffusion_steps, device)
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    if args.evaluate_only:
        metrics = evaluate(head, base, validation, clearance_mean, clearance_scale,
                           base_state, condition_mean, condition_scale, abar, args, device)
        output.write_text(json.dumps({"probe": "frozen_se3_clearance_adapter_v1",
                          "final": metrics, "sealed_test_used": False}, indent=2) + "\n")
        print(json.dumps(metrics)); return
    curve, started, running = [], time.time(), {"loss": 0.0, "x0": 0.0, "contact": 0.0}
    for step_index in range(1, args.steps + 1):
        index = torch.randint(len(train["token"]), (args.batch,), generator=index_generator)
        target = train["token"][index, :, 5:6].to(device)
        target = (target - clearance_mean) / clearance_scale
        condition = (train["condition"][index].to(device) - condition_mean) / condition_scale
        step = torch.randint(args.diffusion_steps, (args.batch,), device=device, generator=generator)
        noise = torch.randn(target.shape, device=device, generator=generator)
        a = abar[step][:, None, None]; noisy = torch.sqrt(a) * target + torch.sqrt(1 - a) * noise
        prediction = head(noisy, step, condition).clamp(-6, 6)
        x0_loss = (prediction - target).square().mean()
        latent = prediction * clearance_scale + clearance_mean
        generated_clearance = torch.nn.functional.softplus(latent[..., 0]) * 0.02
        contact = train["physics_contact"][index].to(device) & train["valid"][index].to(device)
        contact_loss = ((generated_clearance / 0.02).square() * contact).sum() / contact.sum().clamp_min(1)
        loss = x0_loss + args.contact_weight * contact_loss
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        for key, value in {"loss": loss, "x0": x0_loss, "contact": contact_loss}.items(): running[key] += float(value.detach())
        if step_index % args.check_every == 0:
            metrics = evaluate(head, base, validation, clearance_mean, clearance_scale,
                               base_state, condition_mean, condition_scale, abar, args, device)
            metrics.update({f"train_{key}": value / args.check_every for key, value in running.items()})
            metrics.update(step=step_index, elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics); print(json.dumps(metrics), flush=True)
            checkpoint = {"model": head.state_dict(), "curve": curve, "args": vars(args),
                          "clearance_mean": clearance_mean.cpu(), "clearance_scale": clearance_scale.cpu()}
            torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
            output.write_text(json.dumps({"probe": "frozen_se3_clearance_adapter_v1", "curve": curve,
                              "final": curve[-1], "sealed_test_used": False}, indent=2) + "\n")
            running = {key: 0.0 for key in running}
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
