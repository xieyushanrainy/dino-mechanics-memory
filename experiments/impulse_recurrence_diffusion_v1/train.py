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
    ANGULAR_IMPULSE,
    CHANNELS,
    CONTACT,
    LINEAR_IMPULSE,
    RESIDUAL_ANGULAR,
    RESIDUAL_LINEAR,
    WrenchDenoiser,
    closest_lever_arm,
    decode_wrench_recurrence,
    make_wrench_targets,
    sample_wrench_ddim,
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


def decode_clean(clean, batch, mean, scale, gravity, contact_mode, coupled_torque=False):
    physical = clean * scale + mean
    probability = torch.sigmoid(3.0 * physical[..., CONTACT])
    active = batch["oracle_contact"] if contact_mode == "oracle" else probability
    com, rotation, velocity, omega = decode_wrench_recurrence(
        physical, batch["observed_com"], batch["observed_rotation"], batch["radius"],
        batch["physics_boundary_normal"], active, gravity, True,
        batch["physics_reference"], batch["physics_boundary_point"], coupled_torque,
    )
    return physical, probability, active, com, rotation, velocity, omega


def physics_loss(clean, batch, mean, scale, gravity, contact_mode, coupled_torque=False):
    physical, probability, active_bool, com, rotation, velocity, omega = decode_clean(
        clean, batch, mean, scale, gravity, contact_mode, coupled_torque
    )
    if contact_mode == "oracle":
        active = active_bool.to(clean.dtype)
    else:
        active = probability * batch["physics_boundary_mask"][:, None]
    plane, _ = geometry_minimum(com[:, None], rotation[:, None], batch)
    gap = plane[:, 0]
    mask = batch["physics_boundary_mask"][:, None] & batch["valid"][:, :, None]
    inactive = mask.to(gap.dtype) * (1 - active)
    attraction = ((gap.clamp(-0.2, 0.2) / 0.02).square() * active).sum()
    attraction = attraction / active.sum().clamp_min(1)
    penetration = ((torch.relu(-gap).clamp_max(0.1) / 0.01).square() * inactive).sum()
    penetration = penetration / inactive.sum().clamp_min(1)

    normal = torch.nn.functional.normalize(batch["physics_boundary_normal"], dim=-1)
    linear = physical[..., LINEAR_IMPULSE].reshape(*physical.shape[:-1], 6, 3)
    angular = physical[..., ANGULAR_IMPULSE].reshape(*physical.shape[:-1], 6, 3)
    normal_component = (linear * normal[:, None]).sum(-1)
    attractive = (torch.relu(-normal_component).square() * active).sum()
    attractive = attractive / active.sum().clamp_min(1)
    lever = closest_lever_arm(
        com, rotation, batch["physics_reference"], batch["physics_boundary_point"],
        batch["physics_boundary_normal"],
    ) / batch["radius"][:, None, None, None].clamp_min(1e-6)
    lever_torque = torch.linalg.cross(lever, linear)
    angular_correction = angular if coupled_torque else angular - lever_torque
    wrench = (angular_correction.square().sum(-1) * active).sum()
    wrench = wrench / active.sum().clamp_min(1)
    residual_linear = physical[..., RESIDUAL_LINEAR]
    residual_angular = physical[..., RESIDUAL_ANGULAR]
    residual = residual_linear.square().sum(-1) + residual_angular.square().sum(-1)
    residual = (residual * batch["valid"]).sum() / batch["valid"].sum().clamp_min(1)
    rest = batch["physics_rest"] & batch["valid"]
    rest_speed = ((velocity / 0.02).square().sum(-1) * rest).sum() / rest.sum().clamp_min(1)
    rest_angular = (((torch.linalg.vector_norm(omega, dim=-1) / math.radians(1)).square())
                    * rest).sum() / rest.sum().clamp_min(1)
    # A small per-step wrench error can grow quadratically after integration.
    # Supervise the induced path directly, with extra weight on later frames,
    # while keeping the wrench recurrence as the sole source of pose.
    late = torch.linspace(1.0, 3.0, com.shape[1], device=clean.device)[None]
    valid = batch["valid"].to(clean.dtype)
    path_weight = late * valid
    com_error = ((com - batch["com"]) / batch["radius"][:, None, None].clamp_min(1e-6))
    com_path = (com_error.square().sum(-1) * path_weight).sum() / path_weight.sum().clamp_min(1)
    rotation_path = (
        rotation_geodesic(rotation, batch["rotation"]).square() * path_weight
    ).sum() / path_weight.sum().clamp_min(1)
    velocity_path = (
        (velocity - batch["target_velocity"]).square().sum(-1) * path_weight
    ).sum() / path_weight.sum().clamp_min(1)
    omega_path = (
        (omega - batch["target_omega"]).square().sum(-1) * path_weight
    ).sum() / path_weight.sum().clamp_min(1)
    trajectory = com_path + rotation_path + 0.25 * velocity_path + 0.25 * omega_path
    total = (
        0.15 * attraction + 0.15 * penetration + 0.05 * attractive
        + 0.01 * wrench + 0.02 * residual
        + 0.02 * rest_speed + 0.01 * rest_angular
    )
    return total, {
        "active_gap_loss": attraction,
        "inactive_penetration_loss": penetration,
        "attractive_impulse_loss": attractive,
        "wrench_consistency_loss": wrench,
        "residual_wrench_loss": residual,
        "rest_speed_loss": rest_speed,
        "rest_angular_loss": rest_angular,
        "trajectory_loss": trajectory,
        "trajectory_com_loss": com_path,
        "trajectory_rotation_loss": rotation_path,
    }


def repeat_batch(source, samples):
    size = len(source["token"])
    return {
        key: value[:, None].expand(size, samples, *value.shape[1:]).reshape(
            size * samples, *value.shape[1:]
        )
        for key, value in source.items()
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
        "contact_fn", "corner_tp", "corner_fn", "residual_wrench",
        "negative_normal_rate",
    )}
    count = 0
    generator = torch.Generator(device=device).manual_seed(1042)
    for start in range(0, len(data["token"]), args.eval_batch):
        end = min(start + args.eval_batch, len(data["token"]))
        source = {key: value[start:end].to(device) for key, value in data.items()}
        size = end - start
        batch = repeat_batch(source, args.samples)
        condition = (batch["condition"] - condition_mean) / condition_scale
        clean = sample_wrench_ddim(
            model, condition, geometry_payload(batch, gravity), batch["oracle_contact"],
            (size * args.samples, args.frames, CHANNELS), args.diffusion_steps, generator,
        )
        physical, probability, _, com, rotation, velocity, omega = decode_clean(
            clean, batch, mean, scale, gravity, args.contact_mode, args.coupled_torque
        )
        com = com.reshape(size, args.samples, args.frames, 3)
        rotation = rotation.reshape(size, args.samples, args.frames, 3, 3)
        velocity = velocity.reshape(size, args.samples, args.frames, 3)
        omega = omega.reshape(size, args.samples, args.frames, 3)
        probability = probability.reshape(size, args.samples, args.frames, 6)
        physical = physical.reshape(size, args.samples, args.frames, CHANNELS)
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
        residual = torch.cat((
            physical[:, :, :, RESIDUAL_LINEAR], physical[:, :, :, RESIDUAL_ANGULAR]
        ), -1)
        residual_per_sample = (
            (residual.square().sum(-1) * valid).sum(-1)
            / valid.sum(-1).clamp_min(1)
        )
        totals["residual_wrench"] += float(residual_per_sample.mean(1).sum())
        linear = physical[:, 0, :, LINEAR_IMPULSE].reshape(size, args.frames, 6, 3)
        normal = torch.nn.functional.normalize(source["physics_boundary_normal"], dim=-1)
        negative = ((linear * normal[:, None]).sum(-1) < 0) & truth
        totals["negative_normal_rate"] += float(
            negative.sum() / truth.sum().clamp_min(1) * size
        )
        count += size
    result = {key: value / max(count, 1) for key, value in totals.items()
              if key not in {"contact_tp", "contact_fp", "contact_fn", "corner_tp", "corner_fn"}}
    precision = totals["contact_tp"] / max(totals["contact_tp"] + totals["contact_fp"], 1)
    recall = totals["contact_tp"] / max(totals["contact_tp"] + totals["contact_fn"], 1)
    result["contact_precision"] = precision
    result["contact_recall"] = recall
    result["contact_f1"] = 2 * precision * recall / max(precision + recall, 1e-12)
    result["corner_recall"] = totals["corner_tp"] / max(
        totals["corner_tp"] + totals["corner_fn"], 1
    )
    model.train()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--pose-checkpoint", default="runs/diffusion_rigid_trace_v1/realistic_se3_posthoc20k.pt")
    parser.add_argument("--resume-model", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--contact-mode", choices=("oracle", "predicted"), required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=2)
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--refinement-blocks", type=int, default=2)
    parser.add_argument("--physics-weight", type=float, default=0.01)
    parser.add_argument("--trajectory-weight", type=float, default=0.1)
    parser.add_argument("--coupled-torque", action="store_true")
    parser.add_argument("--check-every", type=int, default=2500)
    args = parser.parse_args()

    seed_all(42)
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, gravity = make_wrench_targets(
        stack(payload["train"], True), coupled_torque=args.coupled_torque
    )
    validation, _ = make_wrench_targets(
        stack(payload["validation"], True), gravity, args.coupled_torque
    )
    args.frames = train["token"].shape[1]
    mean = train["token"].mean((0, 1), keepdim=True).to(device)
    scale = train["token"].std((0, 1), keepdim=True).clamp_min(1e-3).to(device)
    condition_mean = train["condition"].mean(0, keepdim=True).to(device)
    condition_scale = train["condition"].std(0, keepdim=True).clamp_min(1e-3).to(device)
    gravity = gravity.to(device)
    _, abar = cosine_schedule(args.diffusion_steps, device)
    model = WrenchDenoiser(
        train["condition"].shape[-1], args.frames, abar, mean, scale,
        args.width, args.blocks, args.refinement_blocks, args.contact_mode,
        args.coupled_torque,
    ).to(device)
    pose = torch.load(args.pose_checkpoint, map_location=device, weights_only=False)
    model.initialize_temporal(pose["model"])
    if args.resume_model:
        resumed = torch.load(args.resume_model, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model"], strict=True)
        print(f"resumed {args.resume_model}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started, curve = time.time(), []
    keys = (
        "loss", "diffusion_initial", "diffusion_contact", "diffusion_linear",
        "diffusion_angular", "diffusion_residual", "physics", "active_gap_loss",
        "inactive_penetration_loss", "attractive_impulse_loss",
        "wrench_consistency_loss", "residual_wrench_loss", "rest_speed_loss",
        "rest_angular_loss",
        "trajectory_loss", "trajectory_com_loss", "trajectory_rotation_loss",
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
        prediction = model(
            noisy, step, condition, geometry_payload(batch, gravity), batch["oracle_contact"]
        )
        initial_loss = (prediction[..., :6] - noise[..., :6]).square().mean()
        contact_loss = (prediction[..., CONTACT] - noise[..., CONTACT]).square().mean()
        linear_loss = (prediction[..., LINEAR_IMPULSE] - noise[..., LINEAR_IMPULSE]).square().mean()
        angular_loss = (prediction[..., ANGULAR_IMPULSE] - noise[..., ANGULAR_IMPULSE]).square().mean()
        residual_loss = (prediction[..., 48:54] - noise[..., 48:54]).square().mean()
        diffusion = (
            initial_loss + 0.25 * contact_loss + linear_loss + angular_loss
            + 0.5 * residual_loss
        )
        clean_prediction = ((noisy - torch.sqrt(1 - a) * prediction) / torch.sqrt(a)).clamp(-6, 6)
        selected = step < args.diffusion_steps // 2
        if bool(selected.any()):
            selected_batch = {key: value[selected] for key, value in batch.items()}
            physical_loss, values = physics_loss(
                clean_prediction[selected], selected_batch, mean, scale,
                gravity, args.contact_mode, args.coupled_torque,
            )
        else:
            physical_loss = torch.zeros((), device=device)
            values = {key: torch.zeros((), device=device) for key in (
                "active_gap_loss", "inactive_penetration_loss", "attractive_impulse_loss",
                "wrench_consistency_loss", "residual_wrench_loss", "rest_speed_loss",
                "rest_angular_loss",
                "trajectory_loss", "trajectory_com_loss", "trajectory_rotation_loss",
            )}
        loss = (
            diffusion + args.physics_weight * physical_loss
            + args.trajectory_weight * values["trajectory_loss"]
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running["loss"] += float(loss.detach())
        running["diffusion_initial"] += float(initial_loss.detach())
        running["diffusion_contact"] += float(contact_loss.detach())
        running["diffusion_linear"] += float(linear_loss.detach())
        running["diffusion_angular"] += float(angular_loss.detach())
        running["diffusion_residual"] += float(residual_loss.detach())
        running["physics"] += float(physical_loss.detach())
        for key, value in values.items():
            running[key] += float(value.detach())
        if (step_index + 1) % args.check_every == 0 or step_index + 1 == args.steps:
            metrics = evaluate(
                model, validation, mean, scale, condition_mean, condition_scale,
                gravity, args, device,
            )
            window = min(args.check_every, step_index + 1)
            metrics.update({f"train_{key}": value / window for key, value in running.items()})
            metrics.update(step=step_index + 1, elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics)
            print(json.dumps(metrics), flush=True)
            torch.save({"model": model.state_dict(), "curve": curve, "args": vars(args)},
                       output.with_name(f"{output.stem}_step{step_index + 1}.pt"))
            running = {key: 0.0 for key in running}
    report = {
        "probe": "impulse_recurrence_diffusion_v1",
        "contact_mode": args.contact_mode,
        "gravity_radius_per_frame2": gravity.cpu().tolist(),
        "train_episodes": len(train["token"]),
        "validation_episodes": len(validation["token"]),
        "sealed_test_used": False,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "curve": curve, "final": curve[-1], "args": vars(args),
        "elapsed_minutes": (time.time() - started) / 60,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    torch.save({
        "model": model.state_dict(), "report": report,
        "token_mean": mean.cpu(), "token_scale": scale.cpu(),
        "condition_mean": condition_mean.cpu(), "condition_scale": condition_scale.cpu(),
    }, output.with_suffix(".pt"))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
