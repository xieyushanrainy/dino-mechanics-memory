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
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule, decode_increments
from experiments.diffusion_rigid_trace_v1.train_kubric import stack

from .core import MechanicsDenoiser, sample_mechanics_ddim


DEG = 180.0 / math.pi


def plane_geometry(data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    position = data["com"][:, :, None] + torch.einsum(
        "bni,btij->btnj", data["physics_reference"], data["rotation"]
    )
    normal = torch.nn.functional.normalize(data["physics_boundary_normal"], dim=-1)
    relative = position[..., None, :] - data["physics_boundary_point"][:, None, None]
    gap = torch.einsum("btnmi,bmi->btnm", relative, normal).amin(2)
    gap = gap / data["radius"][:, None, None].clamp_min(1e-6)
    active = (
        (gap <= 0.02) & data["physics_boundary_mask"][:, None]
        & data["valid"][:, :, None]
    )
    return gap, active


def estimate_gravity(data: dict[str, torch.Tensor], active: torch.Tensor) -> torch.Tensor:
    previous = torch.cat((data["observed_com"][:, None], data["com"][:, :-1]), 1)
    velocity = (data["com"] - previous) / data["radius"][:, None, None].clamp_min(1e-6)
    acceleration = velocity[:, 1:] - velocity[:, :-1]
    free = (~active[:, 1:].any(-1)) & data["valid"][:, 1:]
    values = acceleration[free]
    if not len(values):
        raise RuntimeError("cannot estimate gravity: no valid free-flight frames")
    return values.median(0).values


def impulse_targets(data: dict[str, torch.Tensor], active: torch.Tensor,
                    gravity: torch.Tensor) -> torch.Tensor:
    previous = torch.cat((data["observed_com"][:, None], data["com"][:, :-1]), 1)
    velocity = (data["com"] - previous) / data["radius"][:, None, None].clamp_min(1e-6)
    acceleration = torch.zeros_like(velocity)
    acceleration[:, 1:] = velocity[:, 1:] - velocity[:, :-1]
    residual = acceleration - gravity[None, None]
    normal = torch.nn.functional.normalize(data["physics_boundary_normal"], dim=-1)
    matrix = normal[:, None].transpose(-1, -2).expand(-1, acceleration.shape[1], -1, -1)
    matrix = matrix * active[:, :, None].to(matrix.dtype)
    impulse = torch.einsum("btmi,bti->btm", torch.linalg.pinv(matrix), residual)
    impulse = torch.relu(impulse) * active
    gravity_scale = torch.linalg.vector_norm(gravity).clamp_min(1e-5)
    return torch.log1p(impulse / gravity_scale)


def prepare(data: dict[str, torch.Tensor], gravity: torch.Tensor | None = None):
    _, active = plane_geometry(data)
    if gravity is None:
        gravity = estimate_gravity(data, active)
    impulse = impulse_targets(data, active, gravity)
    contact = active.to(torch.float32) * 2 - 1
    data["oracle_contact"] = active
    data["target_impulse"] = impulse
    data["token"] = torch.cat((data["token"], contact, impulse), -1)
    return data, gravity


def geometry_payload(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "prior_token": batch["prior_token"],
        "observed_rotation": batch["observed_rotation"],
        "observed_com": batch["observed_com"],
        "radius": batch["radius"],
        "reference": batch["physics_reference"],
        "boundary_point": batch["physics_boundary_point"],
        "boundary_normal": batch["physics_boundary_normal"],
        "boundary_mask": batch["physics_boundary_mask"],
    }


def decode_clean(clean: torch.Tensor, batch: dict[str, torch.Tensor],
                 mean: torch.Tensor, scale: torch.Tensor):
    physical = clean * scale + mean
    pose = physical[..., :6] + batch["prior_token"]
    com, rotation = decode_increments(
        pose, batch["observed_rotation"], batch["observed_com"], batch["radius"], True
    )
    contact = torch.sigmoid(3.0 * physical[..., 6:12])
    impulse = torch.expm1(torch.relu(physical[..., 12:18])).clamp_max(20.0)
    return physical, com, rotation, contact, impulse


def mechanics_loss(clean: torch.Tensor, batch: dict[str, torch.Tensor], mean, scale,
                   gravity: torch.Tensor, contact_mode: str):
    _, com, rotation, predicted_contact, impulse_units = decode_clean(clean, batch, mean, scale)
    plane, _ = geometry_minimum(com[:, None], rotation[:, None], batch)
    gap = plane[:, 0]
    mask = batch["physics_boundary_mask"][:, None] & batch["valid"][:, :, None]
    if contact_mode == "oracle":
        active = batch["oracle_contact"].to(gap.dtype)
    else:
        active = predicted_contact * mask
    inactive = mask.to(gap.dtype) * (1 - active)
    active_gap = ((gap.clamp(-0.2, 0.2) / 0.02).square() * active).sum()
    active_gap = active_gap / active.sum().clamp_min(1)
    penetration = ((torch.relu(-gap).clamp_max(0.1) / 0.01).square() * inactive).sum()
    penetration = penetration / inactive.sum().clamp_min(1)

    previous = torch.cat((batch["observed_com"][:, None], com[:, :-1]), 1)
    velocity = (com - previous) / batch["radius"][:, None, None].clamp_min(1e-6)
    acceleration = torch.zeros_like(velocity)
    acceleration[:, 1:] = velocity[:, 1:] - velocity[:, :-1]
    normal = torch.nn.functional.normalize(batch["physics_boundary_normal"], dim=-1)
    required = torch.einsum("bti,bmi->btm", acceleration - gravity[None, None], normal)
    gravity_scale = torch.linalg.vector_norm(gravity).clamp_min(1e-5)
    impulse = impulse_units * gravity_scale
    momentum = (((required - impulse) / gravity_scale).square() * active).sum()
    momentum = momentum / active.sum().clamp_min(1)

    rest = batch["physics_rest"] & batch["valid"]
    rest_speed = ((velocity / 0.02).square().sum(-1) * rest).sum() / rest.sum().clamp_min(1)
    previous_rotation = torch.cat((batch["observed_rotation"][:, None], rotation[:, :-1]), 1)
    angular = rotation_geodesic(previous_rotation, rotation)
    rest_angular = (((angular / math.radians(1.0)).square()) * rest).sum()
    rest_angular = rest_angular / rest.sum().clamp_min(1)
    total = (
        0.20 * active_gap + 0.20 * penetration + 0.10 * momentum
        + 0.03 * rest_speed + 0.01 * rest_angular
    )
    values = {
        "active_gap_loss": active_gap,
        "inactive_penetration_loss": penetration,
        "momentum_loss": momentum,
        "rest_speed_loss": rest_speed,
        "rest_angular_loss": rest_angular,
    }
    return total, values


def repeat_batch(batch: dict[str, torch.Tensor], samples: int):
    size = len(batch["token"])
    output = {}
    for key, value in batch.items():
        output[key] = value[:, None].expand(size, samples, *value.shape[1:]).reshape(
            size * samples, *value.shape[1:]
        )
    return output


@torch.no_grad()
def evaluate(model, data, mean, scale, condition_mean, condition_scale,
             gravity, args, device):
    model.eval()
    totals = {key: 0.0 for key in (
        "best_rotation", "committed_rotation", "spike", "invalid_path_fraction",
        "active_plane_floating", "rest_speed", "rest_angular_speed",
        "episode_has_valid_sample", "episode_has_joint_plausible_sample",
        "contact_tp", "contact_fp", "contact_fn", "corner_tp", "corner_fn",
        "momentum_residual", "rest_support_ratio",
    )}
    count = 0
    generator = torch.Generator(device=device).manual_seed(1042)
    for start in range(0, len(data["token"]), args.eval_batch):
        end = min(start + args.eval_batch, len(data["token"]))
        source = {key: value[start:end].to(device) for key, value in data.items()}
        size = end - start
        batch = repeat_batch(source, args.samples)
        condition = (batch["condition"] - condition_mean) / condition_scale
        clean = sample_mechanics_ddim(
            model, condition, geometry_payload(batch), batch["oracle_contact"],
            (size * args.samples, args.frames, model.channels),
            args.diffusion_steps, generator,
        )
        _, com, rotation, contact_probability, impulse_units = decode_clean(
            clean, batch, mean, scale
        )
        com = com.reshape(size, args.samples, args.frames, 3)
        rotation = rotation.reshape(size, args.samples, args.frames, 3, 3)
        contact_probability = contact_probability.reshape(
            size, args.samples, args.frames, 6
        )
        impulse_units = impulse_units.reshape(size, args.samples, args.frames, 6)
        valid = source["valid"][:, None]
        error = rotation_geodesic(rotation, source["rotation"][:, None]) * DEG
        per_sample = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        totals["best_rotation"] += float(per_sample.min(1).values.sum())
        totals["committed_rotation"] += float(per_sample[:, 0].sum())
        predicted_step = rotation_geodesic(rotation[:, 0, 1:], rotation[:, 0, :-1]) * DEG
        truth_step = rotation_geodesic(source["rotation"][:, 1:], source["rotation"][:, :-1]) * DEG
        totals["spike"] += float((predicted_step.max(-1).values /
                                  truth_step.max(-1).values.clamp_min(1e-3) > 3).sum())
        plane, minimum = geometry_minimum(com, rotation, source)
        invalid = torch.relu(-minimum).amax(-1) > 0.01
        totals["invalid_path_fraction"] += float(invalid.float().mean(1).sum())
        totals["episode_has_valid_sample"] += float((~invalid).any(1).sum())
        active = source["oracle_contact"][:, None] & valid[..., None]
        floating = ((plane > 0.02) & active).sum((-1, -2)) / active.sum((-1, -2)).clamp_min(1)
        totals["active_plane_floating"] += float(floating.mean(1).sum())
        previous = torch.cat((
            source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
            com[:, :, :-1],
        ), 2)
        velocity = (com - previous) / source["radius"][:, None, None, None].clamp_min(1e-6)
        speed = torch.linalg.vector_norm(velocity, dim=-1)
        rest = source["physics_rest"][:, None] & valid
        rest_speed = (speed * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        totals["rest_speed"] += float(rest_speed.mean(1).sum())
        previous_rotation = torch.cat((
            source["observed_rotation"][:, None, None].expand(-1, args.samples, -1, -1, -1),
            rotation[:, :, :-1],
        ), 2)
        angular = rotation_geodesic(previous_rotation, rotation) * DEG
        rest_angular = (angular * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        totals["rest_angular_speed"] += float(rest_angular.mean(1).sum())
        joint = (~invalid) & (floating <= 0.1) & (rest_speed <= 0.02)
        totals["episode_has_joint_plausible_sample"] += float(joint.any(1).sum())

        predicted_contact = contact_probability[:, 0] >= 0.5
        truth_contact = source["oracle_contact"] & source["valid"][:, :, None]
        mask = source["physics_boundary_mask"][:, None] & source["valid"][:, :, None]
        totals["contact_tp"] += float((predicted_contact & truth_contact).sum())
        totals["contact_fp"] += float((predicted_contact & ~truth_contact & mask).sum())
        totals["contact_fn"] += float((~predicted_contact & truth_contact).sum())
        corner = truth_contact.sum(-1) >= 2
        totals["corner_tp"] += float((predicted_contact & truth_contact & corner[..., None]).sum())
        totals["corner_fn"] += float((~predicted_contact & truth_contact & corner[..., None]).sum())

        acceleration = torch.zeros_like(velocity)
        acceleration[:, :, 1:] = velocity[:, :, 1:] - velocity[:, :, :-1]
        normal = torch.nn.functional.normalize(source["physics_boundary_normal"], dim=-1)
        required = torch.einsum(
            "bsti,bmi->bstm", acceleration - gravity[None, None, None], normal
        )
        gravity_scale = torch.linalg.vector_norm(gravity).clamp_min(1e-5)
        impulse = impulse_units * gravity_scale
        residual = (((required - impulse) / gravity_scale).square() * active).sum((-1, -2))
        residual = residual / active.sum((-1, -2)).clamp_min(1)
        totals["momentum_residual"] += float(residual.mean(1).sum())
        support = (impulse * active * torch.einsum(
            "bmi,i->bm", normal, -gravity / gravity_scale
        )[:, None, None]).sum(-1)
        rest_support = (support * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        totals["rest_support_ratio"] += float((rest_support / gravity_scale).mean(1).sum())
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
    parser.add_argument("--initialize-mechanics", default="")
    parser.add_argument("--resume-model", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--geometry", choices=("attention", "gnn"), required=True)
    parser.add_argument("--contact-mode", choices=("oracle", "predicted"), required=True)
    parser.add_argument("--graph-pooling", choices=("mean", "contact"), default="mean")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--eval-batch", type=int, default=4)
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--refinement-blocks", type=int, default=2)
    parser.add_argument("--train-pose-blocks", type=int, default=2)
    parser.add_argument("--physics-weight", type=float, default=0.05)
    parser.add_argument("--geometry-scale", type=float, default=None)
    parser.add_argument("--check-every", type=int, default=2500)
    args = parser.parse_args()

    seed_all(42)
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, gravity = prepare(stack(payload["train"], True))
    validation, _ = prepare(stack(payload["validation"], True), gravity)
    args.frames = train["token"].shape[1]
    mean = train["token"].mean((0, 1), keepdim=True).to(device)
    scale = train["token"].std((0, 1), keepdim=True).clamp_min(1e-3).to(device)
    condition_mean = train["condition"].mean(0, keepdim=True).to(device)
    condition_scale = train["condition"].std(0, keepdim=True).clamp_min(1e-3).to(device)
    _, abar = cosine_schedule(args.diffusion_steps, device)
    model = MechanicsDenoiser(
        train["condition"].shape[-1], args.frames, abar, mean, scale,
        args.width, args.blocks, args.refinement_blocks, args.geometry, args.contact_mode,
        args.graph_pooling,
    ).to(device)
    pose = torch.load(args.pose_checkpoint, map_location=device, weights_only=False)
    model.initialize_pose(pose["model"], args.train_pose_blocks)
    if args.initialize_mechanics:
        source = torch.load(args.initialize_mechanics, map_location=device, weights_only=False)["model"]
        target = model.state_dict()
        copied = 0
        for key, value in source.items():
            if key in target and target[key].shape == value.shape and not key.startswith((
                "plane.", "cross_attention.", "boundary_graph.", "point_", "graph_output."
            )) and key != "geometry_gate":
                target[key] = value
                copied += 1
        model.load_state_dict(target)
        print(f"initialized {copied} shared mechanics tensors from {args.initialize_mechanics}")
    if args.resume_model:
        resumed = torch.load(args.resume_model, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model"], strict=True)
        print(f"resumed complete mechanics model from {args.resume_model}")
    model.fixed_geometry_scale = args.geometry_scale
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=args.lr
    )
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    curve, started = [], time.time()
    running = {key: 0.0 for key in (
        "loss", "diffusion_pose", "diffusion_contact", "diffusion_impulse",
        "physics", "active_gap_loss", "inactive_penetration_loss", "momentum_loss",
        "rest_speed_loss", "rest_angular_loss",
    )}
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
            noisy, step, condition, geometry_payload(batch), batch["oracle_contact"]
        )
        pose_loss = (prediction[..., :6] - noise[..., :6]).square().mean()
        contact_loss = (prediction[..., 6:12] - noise[..., 6:12]).square().mean()
        impulse_loss = (prediction[..., 12:18] - noise[..., 12:18]).square().mean()
        diffusion = pose_loss + 0.25 * contact_loss + 0.25 * impulse_loss
        clean_prediction = ((noisy - torch.sqrt(1 - a) * prediction) / torch.sqrt(a)).clamp(-6, 6)
        # At high diffusion noise the provisional clean path is intentionally
        # very uncertain; imposing exact contact there overwhelms score matching.
        # Apply mechanics only in the cleaner half of the schedule, matching the
        # earlier physics-loss control and stable-placement-style late updates.
        selected = step < args.diffusion_steps // 2
        if bool(selected.any()):
            selected_batch = {key: value[selected] for key, value in batch.items()}
            physical, values = mechanics_loss(
                clean_prediction[selected], selected_batch, mean, scale,
                gravity.to(device), args.contact_mode
            )
        else:
            physical = torch.zeros((), device=device)
            values = {key: torch.zeros((), device=device) for key in (
                "active_gap_loss", "inactive_penetration_loss", "momentum_loss",
                "rest_speed_loss", "rest_angular_loss",
            )}
        loss = diffusion + args.physics_weight * physical
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running["loss"] += float(loss.detach())
        running["diffusion_pose"] += float(pose_loss.detach())
        running["diffusion_contact"] += float(contact_loss.detach())
        running["diffusion_impulse"] += float(impulse_loss.detach())
        running["physics"] += float(physical.detach())
        for key, value in values.items():
            running[key] += float(value.detach())
        if (step_index + 1) % args.check_every == 0 or step_index + 1 == args.steps:
            metrics = evaluate(
                model, validation, mean, scale, condition_mean, condition_scale,
                gravity.to(device), args, device,
            )
            window = min(args.check_every, step_index + 1)
            metrics.update({f"train_{key}": value / window for key, value in running.items()})
            metrics.update(step=step_index + 1, elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics)
            print(json.dumps(metrics), flush=True)
            checkpoint = output.with_name(f"{output.stem}_step{step_index + 1}.pt")
            torch.save({"model": model.state_dict(), "curve": curve, "args": vars(args)}, checkpoint)
            running = {key: 0.0 for key in running}
    report = {
        "probe": "learned_contact_mechanics_diffusion_v1",
        "geometry": args.geometry, "contact_mode": args.contact_mode,
        "gravity_radius_per_frame2": gravity.tolist(),
        "train_episodes": len(train["token"]),
        "validation_episodes": len(validation["token"]),
        "sealed_test_used": False,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()
                                    if parameter.requires_grad),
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
