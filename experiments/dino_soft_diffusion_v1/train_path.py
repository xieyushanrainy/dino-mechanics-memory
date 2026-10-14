#!/usr/bin/env python3
"""E1: protected C1 path diffusion with direct DINO conditioning."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like
from experiments.kubric_clearance_diffusion_v1.train_support_conditioned import add_support_labels
from experiments.realistic_box_support_diffusion_v1.core import (
    decode_boundary_chart, encode_boundary_chart, plane_features, signed_plane_minimum,
)

from .model import ProtectedDinoPathDenoiser, load_c1, sample_x0


DEG = 180 / math.pi


def prepare(rows: list[dict]) -> dict[str, torch.Tensor]:
    data = encode_boundary_chart(add_support_labels(stack(rows, True)))
    data["plane_features"] = plane_features(data)
    data["dino_global"] = torch.stack([row["dino_global"] for row in rows])
    data["is_soft"] = torch.tensor([row["family"] == "soft_body" for row in rows])
    return data


def condition(batch, state, device, plan):
    base = (batch["condition"] - state["condition_mean"].to(device))
    base = base / state["condition_scale"].to(device)
    return torch.cat((base, plan), -1)


def normalized_dino(data: dict, mean: torch.Tensor, scale: torch.Tensor) -> dict:
    data["dino_global"] = (data["dino_global"] - mean) / scale
    return data


def rebound(com: torch.Tensor, contact: torch.Tensor, valid: torch.Tensor,
            radius: torch.Tensor) -> torch.Tensor:
    """Maximum post-contact COM rise, normalized by radius."""
    result = []
    for index in range(len(com)):
        frames = (contact[index] & valid[index]).nonzero().flatten()
        if not len(frames):
            result.append(com.new_zeros(())); continue
        tail = com[index, int(frames[0]):, 2] / radius[index].clamp_min(1e-6)
        result.append((tail - torch.cummin(tail, 0).values).amax())
    return torch.stack(result)


@torch.no_grad()
def validate(model, data, state, abar, batch_size, samples, device) -> dict:
    model.eval(); noise_generator = torch.Generator(device=device).manual_seed(314159)
    totals = {key: 0.0 for key in (
        "rigid_x0", "soft_x0", "rigid_rotation", "soft_rotation",
        "rigid_rebound", "soft_rebound", "rigid_target_rebound", "soft_target_rebound",
        "soft_best_rebound_error", "rigid_com_rmse", "soft_com_rmse",
        "rigid_c1_deviation",
    )}
    counts = {"rigid": 0, "soft": 0}
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        size = len(batch["token"])
        clean = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        step = torch.randint(len(abar), (size,), device=device, generator=noise_generator)
        noise = torch.randn(clean.shape, device=device, generator=noise_generator)
        a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        plan = null_plan_like(batch["support_condition"])
        cond = condition(batch, state, device, plan)
        prediction = model(
            noisy, step, cond, batch["plane_features"],
            batch["physics_boundary_mask"], batch["dino_global"],
        ).clamp(-6, 6)
        per_x0 = (prediction - clean).square().mean((1, 2))
        base_prediction = model.base(
            noisy, step, cond, batch["plane_features"], batch["physics_boundary_mask"],
        ).clamp(-6, 6)
        c1_deviation = (prediction - base_prediction).square().mean((1, 2))

        repeat = lambda value: value[:, None].expand(-1, samples, *value.shape[1:]).reshape(
            size * samples, *value.shape[1:],
        )
        repeated = {key: repeat(value) for key, value in batch.items()}
        repeated_plan = null_plan_like(repeated["support_condition"])
        repeated_condition = condition(repeated, state, device, repeated_plan)
        sampled = sample_x0(
            model, abar, repeated_condition, repeated["plane_features"],
            repeated["physics_boundary_mask"], repeated["dino_global"],
            (size * samples, clean.shape[1], clean.shape[2]), noise_generator,
        )
        token = sampled * state["token_scale"].to(device) + state["token_mean"].to(device)
        com, rotation, _ = decode_boundary_chart(
            token, repeated["observed_com"], repeated["observed_rotation"],
            repeated["radius"], repeated["physics_reference"],
            repeated["physics_boundary_point"], repeated["physics_boundary_normal"],
            repeated["physics_boundary_mask"],
        )
        com = com.reshape(size, samples, *com.shape[1:])
        rotation = rotation.reshape(size, samples, *rotation.shape[1:])
        per_rotation = rotation_geodesic(rotation, batch["rotation"][:, None]) * DEG
        per_rotation = (per_rotation * batch["valid"][:, None]).sum(-1)
        per_rotation = per_rotation / batch["valid"].sum(-1, keepdim=True).clamp_min(1)
        com_error = torch.linalg.vector_norm(com - batch["com"][:, None], dim=-1)
        com_rmse = torch.sqrt(
            (com_error.square() * batch["valid"][:, None]).sum(-1)
            / batch["valid"].sum(-1, keepdim=True).clamp_min(1)
        ) / batch["radius"][:, None].clamp_min(1e-6)

        flat_com = com.reshape(size * samples, *com.shape[2:])
        gap = signed_plane_minimum(
            flat_com, rotation.reshape(size * samples, *rotation.shape[2:]),
            repeated["physics_reference"], repeated["physics_boundary_point"],
            repeated["physics_boundary_normal"], repeated["physics_boundary_mask"],
            repeated["radius"],
        ).amin(-1)
        predicted_contact = (gap <= 0.02).reshape(size, samples, -1)
        generated_rebound = rebound(
            flat_com, predicted_contact.reshape(size * samples, -1),
            repeated["valid"], repeated["radius"],
        ).reshape(size, samples)
        target_rebound = rebound(
            batch["com"], batch["physics_contact"], batch["valid"], batch["radius"],
        )
        for name, mask in (("soft", batch["is_soft"]), ("rigid", ~batch["is_soft"])):
            count = int(mask.sum()); counts[name] += count
            if not count: continue
            totals[f"{name}_x0"] += float(per_x0[mask].sum())
            totals[f"{name}_rotation"] += float(per_rotation[mask, 0].sum())
            totals[f"{name}_com_rmse"] += float(com_rmse[mask, 0].sum())
            totals[f"{name}_rebound"] += float(generated_rebound[mask, 0].sum())
            totals[f"{name}_target_rebound"] += float(target_rebound[mask].sum())
            if name == "soft":
                best = (generated_rebound[mask] - target_rebound[mask, None]).abs().amin(-1)
                totals["soft_best_rebound_error"] += float(best.sum())
            else:
                totals["rigid_c1_deviation"] += float(c1_deviation[mask].sum())
    model.train()
    return {
        key: value / max(counts["soft" if key.startswith("soft") else "rigid"], 1)
        for key, value in totals.items()
    } | {"validation_soft_episodes": counts["soft"], "validation_rigid_episodes": counts["rigid"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E1_dino_path.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--minimum-steps", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--trajectory-weight", type=float, default=0.1)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--resume", default="")
    parser.add_argument("--rigid-distill-weight", type=float, default=0.0)
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, validation = prepare(payload["train"]), prepare(payload["validation"])
    dino_mean = train["dino_global"].mean(0, keepdim=True)
    dino_scale = train["dino_global"].std(0, keepdim=True).clamp_min(1e-5)
    train = normalized_dino(train, dino_mean, dino_scale)
    validation = normalized_dino(validation, dino_mean, dino_scale)
    state = torch.load(args.c1, map_location=device, weights_only=False)
    frames = train["token"].shape[1]; condition_dim = train["condition"].shape[-1] + 5
    base = load_c1(state, condition_dim, frames, device)
    model = ProtectedDinoPathDenoiser(
        base, 6, condition_dim, train["dino_global"].shape[-1], frames,
    ).to(device).train()
    if args.resume:
        resumed = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model"])
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )
    _, abar = cosine_schedule(30, device)
    noise_generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    soft_index = train["is_soft"].nonzero().flatten()
    rigid_index = (~train["is_soft"]).nonzero().flatten()
    half = args.batch // 2
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0
    started = time.time(); running = {
        "loss": 0.0, "x0": 0.0, "trajectory": 0.0, "rigid_distill": 0.0,
    }
    for step_index in range(1, args.steps + 1):
        si = soft_index[torch.randint(len(soft_index), (half,), generator=index_generator)]
        ri = rigid_index[torch.randint(len(rigid_index), (args.batch - half,), generator=index_generator)]
        index = torch.cat((si, ri))[torch.randperm(args.batch, generator=index_generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        dropped = (torch.rand(args.batch, generator=index_generator) < 0.5).to(device)
        plan = batch["support_condition"].clone(); plan[dropped] = null_plan_like(plan[dropped])
        cond = condition(batch, state, device, plan)
        diffusion_step = torch.randint(30, (args.batch,), device=device, generator=noise_generator)
        noise = torch.randn(clean.shape, device=device, generator=noise_generator)
        a = abar[diffusion_step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(
            noisy, diffusion_step, cond, batch["plane_features"],
            batch["physics_boundary_mask"], batch["dino_global"],
        ).clamp(-6, 6)
        x0 = (prediction - clean).square().mean()
        rigid = ~batch["is_soft"]
        with torch.no_grad():
            base_prediction = model.base(
                noisy, diffusion_step, cond, batch["plane_features"],
                batch["physics_boundary_mask"],
            ).clamp(-6, 6)
        rigid_distill = (prediction[rigid] - base_prediction[rigid]).square().mean()
        token = prediction * state["token_scale"].to(device) + state["token_mean"].to(device)
        com, rotation, _ = decode_boundary_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["physics_boundary_mask"],
            batch["support_condition"][..., :3], batch["physics_rest"] & ~dropped[:, None],
        )
        valid = batch["valid"].to(com.dtype)
        trajectory = (
            ((com - batch["com"]) / batch["radius"][:, None, None]).square().sum(-1)
            + rotation_geodesic(rotation, batch["rotation"]).square()
        )
        trajectory = (trajectory * valid).sum() / valid.sum().clamp_min(1)
        loss = (x0 + args.trajectory_weight * trajectory
                + args.rigid_distill_weight * rigid_distill)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        for key, value in {"loss": loss, "x0": x0, "trajectory": trajectory,
                           "rigid_distill": rigid_distill}.items():
            running[key] += float(value.detach())
        if step_index % args.check_every: continue
        metrics = validate(model, validation, state, abar, args.batch, args.samples, device)
        objective = (metrics["soft_x0"] + 0.5 * metrics["rigid_x0"]
                     + args.rigid_distill_weight * metrics["rigid_c1_deviation"])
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
            "dino_mean": dino_mean, "dino_scale": dino_scale,
            "architecture": ("protected_c1_direct_dino_path_distilled_v1"
                             if args.rigid_distill_weight else
                             "protected_c1_direct_dino_path_residual_v1"),
            "material_labels_are_inputs": False, "sealed_test_used": False,
        }
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({
            "experiment": "E1_dino_path", "curve": curve,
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
