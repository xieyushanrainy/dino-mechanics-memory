#!/usr/bin/env python3
"""Consolidate S7 into one null/conditioned support denoiser with shared weights."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack

from .core import make_targets
from .support_core import decode_support_chart
from .train_support_conditioned import add_support_labels


def null_plan_like(plan: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(plan)
    result[..., 4] = 1.0
    return result


def normalized_condition(batch, state, device, plan):
    base = ((batch["condition"] - state["condition_mean"].to(device))
            / state["condition_scale"].to(device))
    return torch.cat((base, plan), -1)


@torch.no_grad()
def validation_x0(model, data, state, abar, batch_size, device):
    """Fixed-noise oracle/null objective used only for plateau detection."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(314159)
    total = count = 0
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        clean = ((batch["token"] - state["token_mean"].to(device))
                 / state["token_scale"].to(device))
        step = torch.randint(len(abar), (len(clean),), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        oracle = normalized_condition(batch, state, device, batch["support_condition"])
        null = normalized_condition(batch, state, device,
                                    null_plan_like(batch["support_condition"]))
        oracle_error = (model(noisy, step, oracle).clamp(-6, 6) - clean).square().mean((1, 2))
        null_error = (model(noisy, step, null).clamp(-6, 6) - clean).square().mean((1, 2))
        total += float((0.5 * (oracle_error + null_error)).sum())
        count += len(clean)
    model.train()
    return total / max(count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--pretrained", default="runs/kubric_support_diffusion_v1/S2b_oracle_chart_joint_2000_step500.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--minimum-steps", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--minimum-delta", type=float, default=2e-4)
    parser.add_argument("--rest-fraction", type=float, default=0.5)
    parser.add_argument("--null-fraction", type=float, default=0.5)
    parser.add_argument("--trajectory-weight", type=float, default=0.1)
    parser.add_argument("--contact-weight", type=float, default=0.1)
    parser.add_argument("--angular-weight", type=float, default=1.0)
    args = parser.parse_args()
    seed_all(42); device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = add_support_labels(make_targets(stack(payload["train"], True)))
    validation = add_support_labels(make_targets(stack(payload["validation"], True)))
    frames = train["token"].shape[1]
    state = torch.load(args.pretrained, map_location=device, weights_only=False)
    model = TemporalDenoiser(6, train["condition"].shape[-1] + 5, frames).to(device)
    model.load_state_dict(state["model"]); model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    _, abar = cosine_schedule(30, device)
    noise_generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    rest_index = train["support_episode"].nonzero().flatten()
    moving_index = (~train["support_episode"]).nonzero().flatten()
    rest_count = int(round(args.batch * args.rest_fraction))
    moving_count = args.batch - rest_count
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0
    started = time.time()
    running = {key: 0.0 for key in ("loss", "x0", "trajectory", "contact", "angular")}

    for step_index in range(1, args.steps + 1):
        ri = rest_index[torch.randint(len(rest_index), (rest_count,), generator=index_generator)]
        mi = moving_index[torch.randint(len(moving_index), (moving_count,), generator=index_generator)]
        index = torch.cat((ri, mi))[torch.randperm(args.batch, generator=index_generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean = ((batch["token"] - state["token_mean"].to(device))
                 / state["token_scale"].to(device))
        dropped = ((torch.rand(args.batch, generator=index_generator) < args.null_fraction)
                   & batch["support_episode"].cpu()).to(device)
        plan = batch["support_condition"].clone()
        plan[dropped] = null_plan_like(plan[dropped])
        condition = normalized_condition(batch, state, device, plan)
        diffusion_step = torch.randint(30, (args.batch,), device=device,
                                       generator=noise_generator)
        noise = torch.randn(clean.shape, device=device, generator=noise_generator)
        a = abar[diffusion_step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(noisy, diffusion_step, condition).clamp(-6, 6)
        x0 = (prediction - clean).square().mean()
        token = prediction * state["token_scale"].to(device) + state["token_mean"].to(device)
        chart_active = batch["physics_rest"] & ~dropped[:, None]
        com, rotation, clearance = decode_support_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["support_condition"][..., :3], chart_active,
        )
        valid = batch["valid"].to(com.dtype)
        trajectory = ((((com - batch["com"]) / batch["radius"][:, None, None]).square().sum(-1)
                       + rotation_geodesic(rotation, batch["rotation"]).square()) * valid).sum()
        trajectory = trajectory / valid.sum().clamp_min(1)
        contact = batch["physics_contact"] & batch["valid"]
        contact_loss = ((clearance / 0.02).square() * contact).sum() / contact.sum().clamp_min(1)
        previous_rotation = torch.cat((batch["observed_rotation"][:, None], rotation[:, :-1]), 1)
        target_previous = torch.cat((batch["observed_rotation"][:, None], batch["rotation"][:, :-1]), 1)
        predicted_step = rotation_geodesic(previous_rotation, rotation)
        target_step = rotation_geodesic(target_previous, batch["rotation"])
        rest = batch["physics_rest"] & batch["valid"]
        angular = (((predicted_step - target_step).square()) * rest).sum() / rest.sum().clamp_min(1)
        loss = (x0 + args.trajectory_weight * trajectory
                + args.contact_weight * contact_loss + args.angular_weight * angular)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        for key, value in {"loss": loss, "x0": x0, "trajectory": trajectory,
                           "contact": contact_loss, "angular": angular}.items():
            running[key] += float(value.detach())

        if step_index % args.check_every:
            continue
        held = validation_x0(model, validation, state, abar, args.batch, device)
        improved = held < best - args.minimum_delta
        if improved:
            best, stale = held, 0
        else:
            stale += 1
        metrics = {
            "step": step_index, "validation_x0": held, "best_validation_x0": best,
            "plateau_checks": stale, "improved": improved,
            "elapsed_minutes": (time.time() - started) / 60,
            **{f"train_{key}": value / args.check_every for key, value in running.items()},
        }
        curve.append(metrics); print(json.dumps(metrics), flush=True)
        checkpoint = {
            "model": model.state_dict(), "curve": curve, "args": vars(args),
            "token_mean": state["token_mean"].cpu(), "token_scale": state["token_scale"].cpu(),
            "condition_mean": state["condition_mean"].cpu(),
            "condition_scale": state["condition_scale"].cpu(),
            "train_rows": len(train["token"]), "validation_rows": len(validation["token"]),
            "architecture": "shared_null_then_support_v1", "sealed_test_used": False,
        }
        path = output.with_name(f"{output.stem}_step{step_index}.pt")
        torch.save(checkpoint, path)
        if improved:
            torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({
            "probe": "shared_support_diffusion_v1", "curve": curve,
            "best_step": min(curve, key=lambda row: row["validation_x0"])["step"],
            "stopped_for_plateau": False, "sealed_test_used": False,
        }, indent=2) + "\n")
        running = {key: 0.0 for key in running}
        if step_index >= args.minimum_steps and stale >= args.patience:
            break

    report = json.loads(output.read_text())
    report["stopped_for_plateau"] = stale >= args.patience
    report["final_step"] = curve[-1]["step"]
    report["elapsed_minutes"] = curve[-1]["elapsed_minutes"]
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
