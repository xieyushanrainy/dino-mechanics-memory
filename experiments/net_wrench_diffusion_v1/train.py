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
from experiments.contact_conditioned_diffusion_v1.train_pose import geometry_minimum
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack

from .core import (
    CHANNELS, CONTACT, INITIAL_ANGULAR, INITIAL_LINEAR, NET_ANGULAR, NET_LINEAR,
    NetWrenchDenoiser, decode_net_wrench, make_net_targets, sample_ddim,
)


DEG = 180.0 / math.pi


def geometry_payload(batch, gravity):
    return {
        "observed_com": batch["observed_com"],
        "observed_rotation": batch["observed_rotation"],
        "radius": batch["radius"],
        "reference": batch["physics_reference"],
        "boundary_point": batch["physics_boundary_point"],
        "boundary_normal": batch["physics_boundary_normal"],
        "boundary_mask": batch["physics_boundary_mask"],
        "gravity": gravity,
    }


def decode_clean(clean, batch, mean, scale, gravity):
    physical = clean * scale + mean
    probability = torch.sigmoid(3.0 * physical[..., CONTACT])
    com, rotation, velocity, omega = decode_net_wrench(
        physical, batch["observed_com"], batch["observed_rotation"],
        batch["radius"], gravity,
    )
    return physical, probability, com, rotation, velocity, omega


def physical_losses(clean, batch, mean, scale, gravity, contact_mode,
                    clearance_margin=0.0, active_penetration_weight=1.0,
                    contact_velocity_weight=0.0):
    physical, probability, com, rotation, velocity, omega = decode_clean(
        clean, batch, mean, scale, gravity
    )
    active = batch["oracle_contact"].to(clean.dtype) if contact_mode == "oracle" else probability
    plane, _ = geometry_minimum(com[:, None], rotation[:, None], batch)
    gap = plane[:, 0]
    valid_plane = batch["physics_boundary_mask"][:, None] & batch["valid"][:, :, None]
    inactive = valid_plane.to(clean.dtype) * (1 - active)
    below = (torch.relu(clearance_margin - gap).clamp_max(0.2) / 0.02).square()
    above = (torch.relu(gap - clearance_margin).clamp_max(0.2) / 0.02).square()
    attraction = ((active_penetration_weight * below + above) * active).sum()
    attraction = attraction / active.sum().clamp_min(1)
    penetration = ((torch.relu(-gap).clamp_max(0.1) / 0.01).square() * inactive).sum()
    penetration = penetration / inactive.sum().clamp_min(1)

    normal = torch.nn.functional.normalize(batch["physics_boundary_normal"], dim=-1)
    normal_velocity = torch.einsum("bti,bmi->btm", velocity, normal)
    near = valid_plane.to(clean.dtype) * (gap < 0.05).to(clean.dtype)
    inward = (torch.relu(-normal_velocity).square() * near).sum() / near.sum().clamp_min(1)
    contact_velocity = (normal_velocity.square() * active).sum() / active.sum().clamp_min(1)
    support = torch.einsum("bti,bmi->btm", physical[..., NET_LINEAR], normal)
    attractive_force = (torch.relu(-support).square() * active).sum() / active.sum().clamp_min(1)

    rest = batch["physics_rest"] & batch["valid"]
    rest_force = (physical[..., NET_LINEAR] + gravity[None, None]).square().sum(-1)
    rest_force = (rest_force * rest).sum() / rest.sum().clamp_min(1)
    rest_torque = (physical[..., NET_ANGULAR].square().sum(-1) * rest).sum()
    rest_torque = rest_torque / rest.sum().clamp_min(1)
    rest_speed = (velocity.square().sum(-1) * rest).sum() / rest.sum().clamp_min(1)
    rest_omega = (omega.square().sum(-1) * rest).sum() / rest.sum().clamp_min(1)

    late = torch.linspace(1.0, 3.0, com.shape[1], device=clean.device)[None]
    path_weight = late * batch["valid"].to(clean.dtype)
    com_error = (com - batch["com"]) / batch["radius"][:, None, None].clamp_min(1e-6)
    com_path = (com_error.square().sum(-1) * path_weight).sum() / path_weight.sum().clamp_min(1)
    rotation_path = (rotation_geodesic(rotation, batch["rotation"]).square() * path_weight).sum()
    rotation_path = rotation_path / path_weight.sum().clamp_min(1)
    velocity_path = ((velocity - batch["target_velocity"]).square().sum(-1) * path_weight).sum()
    velocity_path = velocity_path / path_weight.sum().clamp_min(1)
    omega_path = ((omega - batch["target_omega"]).square().sum(-1) * path_weight).sum()
    omega_path = omega_path / path_weight.sum().clamp_min(1)
    trajectory = com_path + rotation_path + 0.25 * velocity_path + 0.25 * omega_path
    physics = (
        0.15 * attraction + 0.2 * penetration + 0.1 * inward
        + contact_velocity_weight * contact_velocity
        + 0.05 * attractive_force + 0.1 * rest_force + 0.05 * rest_torque
        + 0.05 * rest_speed + 0.025 * rest_omega
    )
    return physics, trajectory, {
        "active_gap": attraction, "penetration": penetration, "inward": inward,
        "contact_velocity": contact_velocity,
        "attractive_force": attractive_force, "rest_force": rest_force,
        "rest_torque": rest_torque, "rest_speed_loss": rest_speed,
        "rest_omega_loss": rest_omega, "trajectory": trajectory,
        "trajectory_com": com_path, "trajectory_rotation": rotation_path,
    }


def repeat_batch(source, samples):
    size = len(source["token"])
    return {
        key: value[:, None].expand(size, samples, *value.shape[1:]).reshape(
            size * samples, *value.shape[1:]
        ) for key, value in source.items()
    }


@torch.no_grad()
def evaluate(model, data, mean, scale, condition_mean, condition_scale,
             gravity, args, device):
    model.eval()
    totals = {key: 0.0 for key in (
        "best_rotation", "committed_rotation", "committed_com_rmse", "spike",
        "invalid_path_fraction", "active_plane_floating", "rest_speed",
        "rest_angular_speed", "episode_has_valid_sample",
        "episode_has_joint_plausible_sample", "contact_tp", "contact_fp",
        "contact_fn", "corner_tp", "corner_fn",
    )}
    count = 0
    generator = torch.Generator(device=device).manual_seed(1042)
    for start in range(0, len(data["token"]), args.eval_batch):
        end = min(start + args.eval_batch, len(data["token"]))
        source = {key: value[start:end].to(device) for key, value in data.items()}
        size = end - start
        batch = repeat_batch(source, args.samples)
        condition = (batch["condition"] - condition_mean) / condition_scale
        clean = sample_ddim(
            model, condition, geometry_payload(batch, gravity), batch["oracle_contact"],
            (size * args.samples, args.frames, CHANNELS), generator,
        )
        _, probability, com, rotation, velocity, omega = decode_clean(
            clean, batch, mean, scale, gravity
        )
        com = com.reshape(size, args.samples, args.frames, 3)
        rotation = rotation.reshape(size, args.samples, args.frames, 3, 3)
        velocity = velocity.reshape(size, args.samples, args.frames, 3)
        omega = omega.reshape(size, args.samples, args.frames, 3)
        probability = probability.reshape(size, args.samples, args.frames, 6)
        valid = source["valid"][:, None]
        error = rotation_geodesic(rotation, source["rotation"][:, None]) * DEG
        per_sample = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        totals["best_rotation"] += float(per_sample.min(1).values.sum())
        totals["committed_rotation"] += float(per_sample[:, 0].sum())
        com_error = torch.linalg.vector_norm(com[:, 0] - source["com"], dim=-1)
        totals["committed_com_rmse"] += float(torch.sqrt(
            (com_error.square() * source["valid"]).sum(-1)
            / source["valid"].sum(-1).clamp_min(1)
        ).sum())
        predicted_step = rotation_geodesic(rotation[:, 0, 1:], rotation[:, 0, :-1]) * DEG
        truth_step = rotation_geodesic(source["rotation"][:, 1:], source["rotation"][:, :-1]) * DEG
        totals["spike"] += float((predicted_step.max(-1).values /
                                  truth_step.max(-1).values.clamp_min(1e-3) > 3).sum())
        plane, minimum = geometry_minimum(com, rotation, source)
        invalid = torch.relu(-minimum).amax(-1) > 0.01
        totals["invalid_path_fraction"] += float(invalid.float().mean(1).sum())
        totals["episode_has_valid_sample"] += float((~invalid).any(1).sum())
        oracle_active = source["oracle_contact"][:, None] & valid[..., None]
        floating = ((plane > 0.02) & oracle_active).sum((-1, -2))
        floating = floating / oracle_active.sum((-1, -2)).clamp_min(1)
        totals["active_plane_floating"] += float(floating.mean(1).sum())
        speed = torch.linalg.vector_norm(velocity, dim=-1)
        angular_speed = torch.linalg.vector_norm(omega, dim=-1) * DEG
        rest = source["physics_rest"][:, None] & valid
        rest_speed = (speed * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        rest_angular = (angular_speed * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        totals["rest_speed"] += float(rest_speed.mean(1).sum())
        totals["rest_angular_speed"] += float(rest_angular.mean(1).sum())
        joint = (~invalid) & (floating <= 0.1) & (rest_speed <= 0.02)
        totals["episode_has_joint_plausible_sample"] += float(joint.any(1).sum())
        predicted = probability[:, 0] >= 0.5
        truth = source["oracle_contact"] & source["valid"][:, :, None]
        mask = source["physics_boundary_mask"][:, None] & source["valid"][:, :, None]
        totals["contact_tp"] += float((predicted & truth).sum())
        totals["contact_fp"] += float((predicted & ~truth & mask).sum())
        totals["contact_fn"] += float((~predicted & truth).sum())
        corner = truth.sum(-1) >= 2
        totals["corner_tp"] += float((predicted & truth & corner[..., None]).sum())
        totals["corner_fn"] += float((~predicted & truth & corner[..., None]).sum())
        count += size
    excluded = {"contact_tp", "contact_fp", "contact_fn", "corner_tp", "corner_fn"}
    result = {key: value / max(count, 1) for key, value in totals.items() if key not in excluded}
    precision = totals["contact_tp"] / max(totals["contact_tp"] + totals["contact_fp"], 1)
    recall = totals["contact_tp"] / max(totals["contact_tp"] + totals["contact_fn"], 1)
    result["contact_precision"] = precision
    result["contact_recall"] = recall
    result["contact_f1"] = 2 * precision * recall / max(precision + recall, 1e-12)
    result["corner_recall"] = totals["corner_tp"] / max(totals["corner_tp"] + totals["corner_fn"], 1)
    model.train()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--pose-checkpoint", default="runs/diffusion_rigid_trace_v1/realistic_se3_posthoc20k.pt")
    parser.add_argument("--resume-model", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--contact-mode", choices=("oracle", "predicted"), default="oracle")
    parser.add_argument("--prediction-type", choices=("epsilon", "x0"), default="epsilon")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=2)
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--refinement-blocks", type=int, default=2)
    parser.add_argument("--physics-weight", type=float, default=0.01)
    parser.add_argument("--trajectory-weight", type=float, default=0.1)
    parser.add_argument("--clearance-margin", type=float, default=0.0)
    parser.add_argument("--active-penetration-weight", type=float, default=1.0)
    parser.add_argument("--contact-velocity-weight", type=float, default=0.0)
    parser.add_argument("--physics-timestep-fraction", type=float, default=0.5)
    parser.add_argument("--check-every", type=int, default=500)
    args = parser.parse_args()

    seed_all(42)
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, gravity = make_net_targets(stack(payload["train"], True))
    validation, _ = make_net_targets(stack(payload["validation"], True), gravity)
    args.frames = train["token"].shape[1]
    mean = train["token"].mean((0, 1), keepdim=True).to(device)
    scale = train["token"].std((0, 1), keepdim=True).clamp_min(1e-3).to(device)
    condition_mean = train["condition"].mean(0, keepdim=True).to(device)
    condition_scale = train["condition"].std(0, keepdim=True).clamp_min(1e-3).to(device)
    gravity = gravity.to(device)
    _, abar = cosine_schedule(args.diffusion_steps, device)
    model = NetWrenchDenoiser(
        train["condition"].shape[-1], args.frames, abar, mean, scale,
        args.width, args.blocks, args.refinement_blocks, args.contact_mode,
        args.prediction_type,
    ).to(device)
    pose = torch.load(args.pose_checkpoint, map_location=device, weights_only=False)
    model.initialize_temporal(pose["model"])
    if args.resume_model:
        resumed = torch.load(args.resume_model, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started, curve = time.time(), []
    keys = (
        "loss", "prediction_initial", "prediction_contact", "prediction_force",
        "prediction_torque", "physics", "trajectory", "active_gap", "penetration",
        "inward", "contact_velocity", "attractive_force", "rest_force", "rest_torque", "rest_speed_loss",
        "rest_omega_loss", "trajectory_com", "trajectory_rotation",
    )
    running = {key: 0.0 for key in keys}
    for step_index in range(args.steps):
        index = torch.randint(len(train["token"]), (args.batch,), generator=index_generator)
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean = (batch["token"] - mean) / scale
        condition = (batch["condition"] - condition_mean) / condition_scale
        step = torch.randint(args.diffusion_steps, (args.batch,), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(noisy, step, condition, geometry_payload(batch, gravity), batch["oracle_contact"])
        target = noise if args.prediction_type == "epsilon" else clean
        initial_loss = (prediction[..., :6] - target[..., :6]).square().mean()
        contact_loss = (prediction[..., CONTACT] - target[..., CONTACT]).square().mean()
        force_loss = (prediction[..., NET_LINEAR] - target[..., NET_LINEAR]).square().mean()
        torque_loss = (prediction[..., NET_ANGULAR] - target[..., NET_ANGULAR]).square().mean()
        prediction_loss = initial_loss + 0.25 * contact_loss + force_loss + torque_loss
        clean_prediction = model.clean_from_prediction(noisy, step, prediction)
        selected = step < max(1, round(args.diffusion_steps * args.physics_timestep_fraction))
        if bool(selected.any()):
            selected_batch = {key: value[selected] for key, value in batch.items()}
            physics, trajectory, values = physical_losses(
                clean_prediction[selected], selected_batch, mean, scale, gravity,
                args.contact_mode, args.clearance_margin,
                args.active_penetration_weight, args.contact_velocity_weight,
            )
        else:
            physics = trajectory = torch.zeros((), device=device)
            values = {key: torch.zeros((), device=device) for key in keys[7:]}
            values["trajectory"] = trajectory
        loss = prediction_loss + args.physics_weight * physics + args.trajectory_weight * trajectory
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scalars = {
            "loss": loss, "prediction_initial": initial_loss,
            "prediction_contact": contact_loss, "prediction_force": force_loss,
            "prediction_torque": torque_loss, "physics": physics,
            "trajectory": trajectory, **values,
        }
        for key in running:
            running[key] += float(scalars[key].detach())
        if (step_index + 1) % args.check_every == 0 or step_index + 1 == args.steps:
            metrics = evaluate(model, validation, mean, scale, condition_mean,
                               condition_scale, gravity, args, device)
            window = min(args.check_every, step_index + 1)
            metrics.update({f"train_{key}": value / window for key, value in running.items()})
            metrics.update(step=step_index + 1, elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics)
            print(json.dumps(metrics), flush=True)
            checkpoint = {
                "model": model.state_dict(), "curve": curve, "args": vars(args),
                "token_mean": mean.cpu(), "token_scale": scale.cpu(),
                "condition_mean": condition_mean.cpu(), "condition_scale": condition_scale.cpu(),
            }
            torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index + 1}.pt"))
            output.write_text(json.dumps({
                "probe": "net_wrench_boundary_diffusion_v1", "curve": curve,
                "final": curve[-1], "args": vars(args), "sealed_test_used": False,
            }, indent=2) + "\n")
            running = {key: 0.0 for key in running}
    torch.save(checkpoint, output.with_suffix(".pt"))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
