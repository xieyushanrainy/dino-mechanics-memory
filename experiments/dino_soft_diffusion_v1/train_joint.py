#!/usr/bin/env python3
"""E2: jointly diffuse material-dependent path and point deformation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like
from experiments.realistic_box_support_diffusion_v1.core import decode_boundary_chart

from .joint_model import JointPathDeformationDiffusion
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_path import condition, normalized_dino, prepare


def prepare_joint(rows):
    data = prepare(rows)
    for key in (
        "point_reference", "point_dino", "point_valid",
        "target_point_valid", "deformation",
    ):
        data[key] = torch.stack([row[key] for row in rows])
    data["deformation"] = data["deformation"].float()
    return data


def to_world_deformation(data):
    """Rotate canonical residual vectors into the fixed world frame."""
    data["deformation"] = torch.einsum(
        "btni,btij->btnj", data["deformation"], data["rotation"],
    )
    return data


def deformation_metrics(prediction, target, mask, soft):
    valid = mask[..., None].to(prediction.dtype)
    squared = ((prediction - target).square() * valid).sum((1, 2, 3))
    count = valid.sum((1, 2, 3)).clamp_min(1) * 3
    rmse = torch.sqrt(squared / count)
    predicted_amplitude = torch.sqrt((prediction.square() * valid).sum((1, 2, 3)) / count)
    target_amplitude = torch.sqrt((target.square() * valid).sum((1, 2, 3)) / count)
    dot = (prediction * target * valid).sum((1, 2, 3))
    norm = torch.sqrt(
        (prediction.square() * valid).sum((1, 2, 3))
        * (target.square() * valid).sum((1, 2, 3))
    ).clamp_min(1e-8)
    cosine = dot / norm
    return {
        "soft_deformation_rmse": rmse[soft].mean(),
        "soft_amplitude_fraction": (
            predicted_amplitude[soft] / target_amplitude[soft].clamp_min(1e-6)
        ).mean(),
        "soft_direction_cosine": cosine[soft].mean(),
        "rigid_false_deformation": predicted_amplitude[~soft].mean(),
    }


def reconstruction_penetration(deformation, com, rotation, batch,
                               world_deformation=False):
    canonical = batch["point_reference"][:, None] * batch["radius"][:, None, None, None]
    rigid_position = com[:, :, None] + torch.einsum(
        "btni,btij->btnj", canonical, rotation,
    )
    if world_deformation:
        position = rigid_position + deformation * batch["radius"][:, None, None, None]
    else:
        position = com[:, :, None] + torch.einsum(
            "btni,btij->btnj",
            canonical + deformation * batch["radius"][:, None, None, None], rotation,
        )
    floor = batch["physics_boundary_point"][:, :1, 2]
    gap = (position[..., 2] - floor[:, None]) / batch["radius"][:, None, None].clamp_min(1e-6)
    mask = batch["target_point_valid"] & batch["point_valid"][:, None]
    penalty = (torch.relu(-gap) * mask).sum() / mask.sum().clamp_min(1)
    fraction = ((gap < -0.01) & mask).sum() / mask.sum().clamp_min(1)
    return penalty, fraction


@torch.no_grad()
def validate(model, data, state, abar, deformation_scale, batch_size, device,
             fixed_step=None, world_deformation=False):
    model.eval(); generator = torch.Generator(device=device).manual_seed(271828)
    totals = {key: 0.0 for key in (
        "soft_path_x0", "rigid_path_x0", "soft_deformation_x0", "rigid_deformation_x0",
        "soft_deformation_rmse", "soft_amplitude_fraction", "soft_direction_cosine",
        "rigid_false_deformation", "penetration_fraction", "rigid_c1_deviation",
    )}
    counts = {"soft": 0, "rigid": 0, "all": 0}
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        size = len(batch["token"]); soft = batch["is_soft"]
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        clean_deformation = batch["deformation"] / deformation_scale
        step = (
            torch.randint(len(abar), (size,), device=device, generator=generator)
            if fixed_step is None else
            torch.full((size,), int(fixed_step), device=device, dtype=torch.long)
        )
        path_noise = torch.randn(clean_path.shape, device=device, generator=generator)
        deformation_noise = torch.randn(clean_deformation.shape, device=device, generator=generator)
        a = abar[step][:, None, None]
        noisy_path = torch.sqrt(a) * clean_path + torch.sqrt(1 - a) * path_noise
        da = a[..., None]
        noisy_deformation = torch.sqrt(da) * clean_deformation + torch.sqrt(1 - da) * deformation_noise
        plan = null_plan_like(batch["support_condition"])
        cond = condition(batch, state, device, plan)
        predicted_path, predicted_deformation = model(
            noisy_path, noisy_deformation, step, cond, batch["plane_features"],
            batch["physics_boundary_mask"], batch["dino_global"],
            batch["point_reference"], batch["point_dino"], batch["point_valid"],
            observed_com=batch["observed_com"],
            observed_rotation=batch["observed_rotation"], radius=batch["radius"],
            physics_reference=batch["physics_reference"],
            boundary_point=batch["physics_boundary_point"],
            boundary_normal=batch["physics_boundary_normal"],
            boundary_mask=batch["physics_boundary_mask"],
        )
        predicted_path = predicted_path.clamp(-6, 6)
        predicted_deformation = predicted_deformation.clamp(-6, 6)
        path_error = (predicted_path - clean_path).square().mean((1, 2))
        point_mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        deformation_error = (
            (predicted_deformation - clean_deformation).square()
            * point_mask[..., None]
        ).sum((1, 2, 3)) / (point_mask.sum((1, 2)).clamp_min(1) * 3)
        physical_deformation = predicted_deformation * deformation_scale
        metrics = deformation_metrics(
            physical_deformation, batch["deformation"], point_mask, soft,
        )
        token = predicted_path * state["token_scale"].to(device) + state["token_mean"].to(device)
        com, rotation, _ = decode_boundary_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["physics_boundary_mask"],
        )
        _, penetration = reconstruction_penetration(
            physical_deformation, com, rotation, batch, world_deformation,
        )
        base = model.path.base(
            noisy_path, step, cond, batch["plane_features"], batch["physics_boundary_mask"],
        ).clamp(-6, 6)
        deviation = (predicted_path - base).square().mean((1, 2))
        for name, selector in (("soft", soft), ("rigid", ~soft)):
            number = int(selector.sum()); counts[name] += number
            totals[f"{name}_path_x0"] += float(path_error[selector].sum())
            totals[f"{name}_deformation_x0"] += float(deformation_error[selector].sum())
        for key, value in metrics.items():
            count = int(soft.sum()) if key.startswith("soft") else int((~soft).sum())
            if count:
                totals[key] += float(value) * count
        totals["penetration_fraction"] += float(penetration) * size
        totals["rigid_c1_deviation"] += float(deviation[~soft].sum())
        counts["all"] += size
    result = {}
    for key, value in totals.items():
        divisor = counts["soft"] if key.startswith("soft") else (
            counts["rigid"] if key.startswith("rigid") else counts["all"]
        )
        result[key] = value / max(divisor, 1)
    model.train(); return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E2_joint_deformation.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--minimum-steps", type=int, default=1500)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--path-weight", type=float, default=1.0)
    parser.add_argument("--deformation-weight", type=float, default=1.0)
    parser.add_argument("--amplitude-weight", type=float, default=0.2)
    parser.add_argument("--direction-weight", type=float, default=0.1)
    parser.add_argument("--penetration-weight", type=float, default=0.2)
    parser.add_argument("--rigid-distill-weight", type=float, default=2.0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--high-noise-fraction", type=float, default=0.0)
    parser.add_argument("--high-noise-start", type=int, default=20)
    parser.add_argument("--clean-path-condition", action="store_true")
    parser.add_argument("--geometry-condition", action="store_true")
    parser.add_argument("--world-deformation", action="store_true")
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, validation = prepare_joint(payload["train"]), prepare_joint(payload["validation"])
    if args.world_deformation:
        train, validation = to_world_deformation(train), to_world_deformation(validation)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    train = normalized_dino(train, path_state["dino_mean"], path_state["dino_scale"])
    validation = normalized_dino(validation, path_state["dino_mean"], path_state["dino_scale"])
    soft_mask = train["is_soft"][:, None, None] & train["target_point_valid"]
    deformation_scale = torch.sqrt(
        (train["deformation"].square() * soft_mask[..., None]).sum()
        / (soft_mask.sum().clamp_min(1) * 3)
    ).clamp_min(0.005).reshape(1, 1, 1, 1)
    state = torch.load(args.c1, map_location=device, weights_only=False)
    frames = train["token"].shape[1]; condition_dim = train["condition"].shape[-1] + 5
    base = load_c1(state, condition_dim, frames, device)
    path = ProtectedDinoPathDenoiser(
        base, 6, condition_dim, train["dino_global"].shape[-1], frames,
    ).to(device)
    path.load_state_dict(path_state["model"])
    model = JointPathDeformationDiffusion(
        path, condition_dim, clean_path_condition=args.clean_path_condition,
        geometry_condition=args.geometry_condition,
        token_mean=state["token_mean"].to(device),
        token_scale=state["token_scale"].to(device),
    ).to(device).train()
    if args.resume:
        resumed = torch.load(args.resume, map_location=device, weights_only=False)
        resumed_state = resumed["model"]
        input_key = "deformation.input.weight"
        if resumed_state[input_key].shape != model.state_dict()[input_key].shape:
            expanded = torch.zeros_like(model.state_dict()[input_key])
            expanded[:, :resumed_state[input_key].shape[1]] = resumed_state[input_key]
            resumed_state[input_key] = expanded
        model.load_state_dict(resumed_state, strict=False)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )
    _, abar = cosine_schedule(30, device)
    noise_generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    soft_index = train["is_soft"].nonzero().flatten(); rigid_index = (~train["is_soft"]).nonzero().flatten()
    half = args.batch // 2
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0
    running = {key: 0.0 for key in (
        "loss", "path", "deformation", "amplitude", "direction", "penetration", "distill",
    )}
    started = time.time()
    for step_index in range(1, args.steps + 1):
        si = soft_index[torch.randint(len(soft_index), (half,), generator=index_generator)]
        ri = rigid_index[torch.randint(len(rigid_index), (args.batch - half,), generator=index_generator)]
        index = torch.cat((si, ri))[torch.randperm(args.batch, generator=index_generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        clean_deformation = batch["deformation"] / deformation_scale.to(device)
        diffusion_step = torch.randint(30, (args.batch,), device=device, generator=noise_generator)
        if args.high_noise_fraction:
            choose_high = torch.rand(
                args.batch, device=device, generator=noise_generator,
            ) < args.high_noise_fraction
            high_step = torch.randint(
                args.high_noise_start, 30, (args.batch,), device=device,
                generator=noise_generator,
            )
            diffusion_step = torch.where(choose_high, high_step, diffusion_step)
        path_noise = torch.randn(clean_path.shape, device=device, generator=noise_generator)
        deformation_noise = torch.randn(clean_deformation.shape, device=device, generator=noise_generator)
        a = abar[diffusion_step][:, None, None]
        noisy_path = torch.sqrt(a) * clean_path + torch.sqrt(1 - a) * path_noise
        da = a[..., None]
        noisy_deformation = torch.sqrt(da) * clean_deformation + torch.sqrt(1 - da) * deformation_noise
        dropped = (torch.rand(args.batch, generator=index_generator) < 0.5).to(device)
        plan = batch["support_condition"].clone(); plan[dropped] = null_plan_like(plan[dropped])
        cond = condition(batch, state, device, plan)
        predicted_path, predicted_deformation = model(
            noisy_path, noisy_deformation, diffusion_step, cond, batch["plane_features"],
            batch["physics_boundary_mask"], batch["dino_global"],
            batch["point_reference"], batch["point_dino"], batch["point_valid"],
            observed_com=batch["observed_com"],
            observed_rotation=batch["observed_rotation"], radius=batch["radius"],
            physics_reference=batch["physics_reference"],
            boundary_point=batch["physics_boundary_point"],
            boundary_normal=batch["physics_boundary_normal"],
            boundary_mask=batch["physics_boundary_mask"],
        )
        predicted_path = predicted_path.clamp(-6, 6)
        predicted_deformation = predicted_deformation.clamp(-6, 6)
        path_loss = (predicted_path - clean_path).square().mean()
        point_mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        weight = point_mask[..., None].to(predicted_deformation.dtype)
        deformation_loss = ((predicted_deformation - clean_deformation).square() * weight).sum()
        deformation_loss = deformation_loss / (weight.sum().clamp_min(1) * 3)
        physical = predicted_deformation * deformation_scale.to(device)
        soft = batch["is_soft"]
        soft_weight = weight[soft]
        predicted_amplitude = torch.sqrt(
            (physical[soft].square() * soft_weight).sum((1, 2, 3))
            / (soft_weight.sum((1, 2, 3)).clamp_min(1) * 3) + 1e-8
        )
        target_amplitude = torch.sqrt(
            (batch["deformation"][soft].square() * soft_weight).sum((1, 2, 3))
            / (soft_weight.sum((1, 2, 3)).clamp_min(1) * 3) + 1e-8
        )
        amplitude = torch.nn.functional.smooth_l1_loss(
            predicted_amplitude, target_amplitude, beta=0.01,
        )
        predicted_vector = (physical[soft] * soft_weight).flatten(1)
        target_vector = (batch["deformation"][soft] * soft_weight).flatten(1)
        direction = (1 - torch.nn.functional.cosine_similarity(
            predicted_vector, target_vector, dim=-1, eps=1e-4,
        )).mean()
        token = predicted_path * state["token_scale"].to(device) + state["token_mean"].to(device)
        com, rotation, _ = decode_boundary_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["physics_boundary_mask"],
            batch["support_condition"][..., :3], batch["physics_rest"] & ~dropped[:, None],
        )
        penetration, _ = reconstruction_penetration(
            physical, com, rotation, batch, args.world_deformation,
        )
        with torch.no_grad():
            base_path = model.path.base(
                noisy_path, diffusion_step, cond, batch["plane_features"],
                batch["physics_boundary_mask"],
            ).clamp(-6, 6)
        distill = (predicted_path[~soft] - base_path[~soft]).square().mean()
        loss = (args.path_weight * path_loss + args.deformation_weight * deformation_loss
                + args.amplitude_weight * amplitude + args.direction_weight * direction
                + args.penetration_weight * penetration + args.rigid_distill_weight * distill)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nonfinite = [
            name for name, parameter in model.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        ]
        if nonfinite:
            diagnostics = {
                "step": step_index, "nonfinite_gradients": nonfinite[:12],
                **{key: float(value.detach()) for key, value in {
                    "loss": loss, "path": path_loss, "deformation": deformation_loss,
                    "amplitude": amplitude, "direction": direction,
                    "penetration": penetration, "distill": distill,
                }.items()},
            }
            raise FloatingPointError(json.dumps(diagnostics))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        for key, value in {
            "loss": loss, "path": path_loss, "deformation": deformation_loss,
            "amplitude": amplitude, "direction": direction,
            "penetration": penetration, "distill": distill,
        }.items(): running[key] += float(value.detach())
        if step_index % args.check_every: continue
        metrics = validate(
            model, validation, state, abar, deformation_scale.to(device), args.batch, device,
            world_deformation=args.world_deformation,
        )
        terminal = validate(
            model, validation, state, abar, deformation_scale.to(device), args.batch,
            device, fixed_step=len(abar) - 1,
            world_deformation=args.world_deformation,
        )
        metrics.update({f"terminal_{key}": value for key, value in terminal.items()})
        objective = (
            terminal["soft_deformation_x0"]
            + 0.5 * terminal["soft_path_x0"]
            + 0.2 * (1 - terminal["soft_direction_cosine"])
            + 2.0 * terminal["rigid_false_deformation"]
            + args.rigid_distill_weight * terminal["rigid_c1_deviation"]
        )
        improved = objective < best - 2e-4
        if improved: best, stale = objective, 0
        else: stale += 1
        metrics.update({
            "step": step_index, "selection_objective": objective,
            "best_selection_objective": best, "plateau_checks": stale,
            "elapsed_minutes": (time.time() - started) / 60,
            **{f"train_{key}": value / args.check_every for key, value in running.items()},
        })
        curve.append(metrics); print(json.dumps(metrics), flush=True)
        checkpoint = {
            "model": model.state_dict(), "curve": curve, "args": vars(args),
            "token_mean": state["token_mean"].cpu(), "token_scale": state["token_scale"].cpu(),
            "condition_mean": state["condition_mean"].cpu(),
            "condition_scale": state["condition_scale"].cpu(),
            "dino_mean": path_state["dino_mean"], "dino_scale": path_state["dino_scale"],
            "deformation_scale": deformation_scale,
            "architecture": (
                "joint_world_deformation_diffusion_v4"
                if args.world_deformation else
                "joint_pose_geometry_point_deformation_diffusion_v3"
                if args.geometry_condition else
                "joint_clean_path_point_deformation_diffusion_v2"
                if args.clean_path_condition else
                "joint_path_point_deformation_diffusion_v1"
            ),
            "clean_path_condition": args.clean_path_condition,
            "geometry_condition": args.geometry_condition,
            "world_deformation": args.world_deformation,
            "material_labels_are_inputs": False, "deformation_bank": False,
            "sealed_test_used": False,
        }
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({
            "experiment": "E2_joint_deformation", "curve": curve,
            "best_step": min(curve, key=lambda row: row["selection_objective"])["step"],
            "stopped_for_plateau": False, "sealed_test_used": False,
        }, indent=2) + "\n")
        running = {key: 0.0 for key in running}
        if step_index >= args.minimum_steps and stale >= args.patience: break
    report = json.loads(output.read_text())
    report.update(stopped_for_plateau=stale >= args.patience, final_step=curve[-1]["step"],
                  elapsed_minutes=curve[-1]["elapsed_minutes"])
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
