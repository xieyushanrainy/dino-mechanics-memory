#!/usr/bin/env python3
"""S1: oracle support-conditioned joint clearance diffusion on Kubric."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import enumerate_stable_poses

from .audit_support import support_rows
from .core import CHANNELS, decode, make_targets, sample_x0
from .support_core import decode_support_chart
from .train import repeat


DEG = 180 / math.pi
EXTRA_CONDITION = 5


def add_support_labels(data):
    """Add oracle support face, settles flag/onset, and target body-up."""
    features, target_up, rest_episode = [], [], []
    normal = np.array([0.0, 0.0, 1.0])
    for reference, rotation, rest in zip(
            data["physics_reference"], data["rotation"], data["physics_rest"]):
        chosen = torch.zeros(3); target = torch.zeros(3)
        flag, onset = 0.0, 1.0
        frames = rest.nonzero().flatten()
        if len(frames):
            final = int(frames[-1]); truth_up = rotation[final].numpy() @ normal
            poses = [item for item in enumerate_stable_poses(reference.numpy()) if item["stable"]]
            if poses:
                candidates = np.stack([-item["normal"] for item in poses])
                index = int(np.argmax(candidates @ truth_up))
                chosen = torch.from_numpy(candidates[index]).float()
                target = torch.from_numpy(truth_up).float()
                flag = 1.0; onset = float(frames[0]) / max(len(rest) - 1, 1)
        features.append(torch.cat((chosen, torch.tensor([flag, onset]))))
        target_up.append(target); rest_episode.append(bool(flag))
    data["support_condition"] = torch.stack(features)
    data["support_target_up"] = torch.stack(target_up)
    data["support_episode"] = torch.tensor(rest_episode, dtype=torch.bool)
    return data


def initialize_conditioned(state, condition_dim, frames, device):
    model = TemporalDenoiser(CHANNELS, condition_dim + EXTRA_CONDITION, frames).to(device)
    old = state["model"]
    new = model.state_dict()
    for key, value in old.items():
        if key != "condition.0.weight":
            new[key] = value.to(device)
    old_weight = old["condition.0.weight"].to(device)
    new_weight = torch.zeros_like(new["condition.0.weight"])
    width = model.width
    new_weight[:, :condition_dim] = old_weight[:, :condition_dim]
    new_weight[:, condition_dim + EXTRA_CONDITION:] = old_weight[:, condition_dim:condition_dim + width]
    new["condition.0.weight"] = new_weight
    model.load_state_dict(new)
    return model


def model_condition(batch, state, device):
    base = ((batch["condition"] - state["condition_mean"].to(device))
            / state["condition_scale"].to(device))
    return torch.cat((base, batch["support_condition"]), -1)


@torch.no_grad()
def evaluate(model, data, state, abar, args, device):
    model.eval(); generator = torch.Generator(device=device).manual_seed(1042)
    totals = {key: 0.0 for key in (
        "best_rotation", "committed_rotation", "com_rmse", "invalid", "floating",
        "rest_speed", "rest_angular", "joint_sample", "spike",
    )}
    support_records, count = [], 0
    for start in range(0, len(data["token"]), args.eval_batch):
        source_cpu = {key: value[start:start + args.eval_batch] for key, value in data.items()}
        source = {key: value.to(device) for key, value in source_cpu.items()}
        size = len(source["token"]); batch = repeat(source, args.samples)
        condition = model_condition(batch, state, device)
        clean = sample_x0(model, abar, condition, (size * args.samples, args.frames, CHANNELS), generator)
        token = clean * state["token_scale"].to(device) + state["token_mean"].to(device)
        decoder = decode_support_chart if args.support_chart else decode
        decoder_args = (
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"], batch["physics_boundary_normal"],
        )
        if args.support_chart:
            decoder_args += (batch["support_condition"][..., :3], batch["physics_rest"])
        com, rotation, clearance = decoder(*decoder_args)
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
        invalid = (clearance < -1e-6).any(-1)
        totals["invalid"] += float(invalid.float().mean(1).sum())
        contact = source["physics_contact"][:, None] & valid
        floating = ((clearance > 0.02) & contact).sum(-1) / contact.sum(-1).clamp_min(1)
        totals["floating"] += float(floating.mean(1).sum())
        previous = torch.cat((source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
                              com[:, :, :-1]), 2)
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

        rotation_cpu = rotation.cpu()
        for local in range(size):
            rest_mask = source_cpu["physics_rest"][local].numpy().astype(bool)
            if not rest_mask.any():
                continue
            rows = support_rows(
                source_cpu["physics_reference"][local].numpy(), float(source_cpu["radius"][local]),
                rotation_cpu[local].numpy(), rest_mask,
            )
            support_records.append(rows)
        count += size
    flat = [row for episode in support_records for row in episode]
    margins = np.array([value for row in flat for value in row[0]])
    terminal = np.array([row[0][-1] for row in flat])
    result = {key: value / count for key, value in totals.items()}
    result.update({
        "support_episodes": len(support_records),
        "support_unstable_frames": float((margins > 0).mean()),
        "support_terminal_unstable": float((terminal > 0).mean()),
        "support_committed_terminal_unstable": float(np.mean([
            episode[0][0][-1] > 0 for episode in support_records
        ])),
        "support_episode_has_stable_sample": float(np.mean([
            any(row[0][-1] <= 0 for row in episode) for episode in support_records
        ])),
        "support_mean_margin": float(margins.mean()),
    })
    model.train(); return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--pretrained", default="runs/kubric_clearance_diffusion_v1/K2_clearance_3000_step2500.pt")
    parser.add_argument("--resume", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--rest-fraction", type=float, default=0.5)
    parser.add_argument("--trajectory-weight", type=float, default=0.1)
    parser.add_argument("--contact-weight", type=float, default=0.1)
    parser.add_argument("--support-weight", type=float, default=2.0)
    parser.add_argument("--angular-weight", type=float, default=0.0)
    parser.add_argument("--support-chart", action="store_true")
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = add_support_labels(make_targets(stack(payload["train"], True)))
    validation = add_support_labels(make_targets(stack(payload["validation"], True)))
    args.frames = train["token"].shape[1]
    state = torch.load(args.pretrained, map_location=device, weights_only=False)
    model = initialize_conditioned(state, train["condition"].shape[-1], args.frames, device)
    curve = []
    if args.resume:
        resumed = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model"]); curve = resumed.get("curve", [])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    rest_index = train["support_episode"].nonzero().flatten()
    moving_index = (~train["support_episode"]).nonzero().flatten()
    rest_count = int(round(args.batch * args.rest_fraction)); moving_count = args.batch - rest_count
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time(); running = {key: 0.0 for key in (
        "loss", "x0", "trajectory", "contact", "support", "angular",
    )}
    for step_index in range(1, args.steps + 1):
        ri = rest_index[torch.randint(len(rest_index), (rest_count,), generator=index_generator)]
        mi = moving_index[torch.randint(len(moving_index), (moving_count,), generator=index_generator)]
        index = torch.cat((ri, mi))[torch.randperm(args.batch, generator=index_generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        condition = model_condition(batch, state, device)
        step = torch.randint(30, (args.batch,), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[step][:, None, None]; noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(noisy, step, condition).clamp(-6, 6)
        x0 = (prediction - clean).square().mean()
        token = prediction * state["token_scale"].to(device) + state["token_mean"].to(device)
        decoder = decode_support_chart if args.support_chart else decode
        decoder_args = (
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"], batch["physics_boundary_normal"],
        )
        if args.support_chart:
            decoder_args += (batch["support_condition"][..., :3], batch["physics_rest"])
        com, rotation, clearance = decoder(*decoder_args)
        valid = batch["valid"].to(com.dtype)
        trajectory = ((((com - batch["com"]) / batch["radius"][:, None, None]).square().sum(-1)
                       + rotation_geodesic(rotation, batch["rotation"]).square()) * valid).sum()
        trajectory = trajectory / valid.sum().clamp_min(1)
        contact = batch["physics_contact"] & batch["valid"]
        contact_loss = ((clearance / 0.02).square() * contact).sum() / contact.sum().clamp_min(1)
        up = rotation[..., 2]
        support_mask = batch["physics_rest"] & batch["valid"] & batch["support_episode"][:, None]
        support = ((1 - (up * batch["support_target_up"][:, None]).sum(-1).clamp(-1, 1))
                   * support_mask).sum() / support_mask.sum().clamp_min(1)
        previous_rotation = torch.cat((batch["observed_rotation"][:, None], rotation[:, :-1]), 1)
        target_previous = torch.cat((batch["observed_rotation"][:, None], batch["rotation"][:, :-1]), 1)
        predicted_step = rotation_geodesic(previous_rotation, rotation)
        target_step = rotation_geodesic(target_previous, batch["rotation"])
        angular = (((predicted_step - target_step).square()) * support_mask).sum()
        angular = angular / support_mask.sum().clamp_min(1)
        loss = (x0 + args.trajectory_weight * trajectory + args.contact_weight * contact_loss
                + args.support_weight * support + args.angular_weight * angular)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        for key, value in {"loss": loss, "x0": x0, "trajectory": trajectory,
                           "contact": contact_loss, "support": support, "angular": angular}.items():
            running[key] += float(value.detach())
        if step_index % args.check_every == 0:
            metrics = evaluate(model, validation, state, abar, args, device)
            metrics.update({f"train_{key}": value / args.check_every for key, value in running.items()})
            metrics.update(step=step_index, elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics); print(json.dumps(metrics), flush=True)
            checkpoint = {"model": model.state_dict(), "curve": curve, "args": vars(args),
                          "token_mean": state["token_mean"].cpu(), "token_scale": state["token_scale"].cpu(),
                          "condition_mean": state["condition_mean"].cpu(),
                          "condition_scale": state["condition_scale"].cpu()}
            torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
            output.write_text(json.dumps({"probe": "oracle_support_conditioned_diffusion_v1",
                              "curve": curve, "final": curve[-1], "sealed_test_used": False}, indent=2) + "\n")
            running = {key: 0.0 for key in running}
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
