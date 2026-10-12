#!/usr/bin/env python3
"""G1: fine-tune shared support diffusion with multi-object scene clouds."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from experiments.kubric_clearance_diffusion_v1.core import make_targets
from experiments.kubric_clearance_diffusion_v1.support_core import decode_support_chart
from experiments.kubric_clearance_diffusion_v1.train_shared_support import (
    normalized_condition,
    null_plan_like,
)
from experiments.kubric_clearance_diffusion_v1.train_support_conditioned import (
    add_support_labels,
)

from .model import initialize_from_shared


EXTRA_KEYS = (
    "collider_token", "collider_mask", "scene_points", "scene_point_mask",
    "scene_object_mask", "object_contact", "object_contact_neighbours",
)


def prepare(rows):
    data = add_support_labels(make_targets(stack(rows, True)))
    for key in EXTRA_KEYS:
        data[key] = torch.stack([row[key] for row in rows])
    return data


def model_call(model, noisy, step, condition, batch):
    return model(
        noisy, step, condition, batch["collider_token"], batch["collider_mask"],
        batch["scene_points"], batch["scene_point_mask"],
        batch["scene_object_mask"],
    )


@torch.no_grad()
def validation_x0(model, data, state, abar, batch_size, device):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(314159)
    sums = {"all": 0.0, "contact": 0.0, "no_contact": 0.0,
            "multi_neighbour": 0.0}
    counts = {key: 0 for key in sums}
    for start in range(0, len(data["token"]), batch_size):
        batch = {
            key: value[start:start + batch_size].to(device)
            for key, value in data.items()
        }
        clean = ((batch["token"] - state["token_mean"].to(device))
                 / state["token_scale"].to(device))
        step = torch.randint(
            len(abar), (len(clean),), device=device, generator=generator,
        )
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        plans = (batch["support_condition"], null_plan_like(batch["support_condition"]))
        errors = []
        for plan in plans:
            condition = normalized_condition(batch, state, device, plan)
            prediction = model_call(model, noisy, step, condition, batch).clamp(-6, 6)
            errors.append((prediction - clean).square().mean((1, 2)))
        error = 0.5 * (errors[0] + errors[1])
        masks = {
            "all": torch.ones(len(error), dtype=torch.bool, device=device),
            "contact": batch["object_contact"].any(1),
            "no_contact": ~batch["object_contact"].any(1),
            "multi_neighbour": (batch["object_contact_neighbours"] >= 2).any(1),
        }
        for key, mask in masks.items():
            sums[key] += float((error * mask).sum())
            counts[key] += int(mask.sum())
    model.train()
    means = {key: sums[key] / max(counts[key], 1) for key in sums}
    means["balanced"] = 0.5 * (means["contact"] + means["no_contact"])
    return means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/kubric_generic_boundary_v1/G0_scene_cloud_cache.pt")
    parser.add_argument("--pretrained", default="runs/kubric_shared_support_diffusion_v1/full_plateau_best.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--minimum-steps", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--minimum-delta", type=float, default=2e-4)
    parser.add_argument("--null-fraction", type=float, default=0.5)
    parser.add_argument("--trajectory-weight", type=float, default=0.1)
    parser.add_argument("--interaction-weight", type=float, default=0.5)
    parser.add_argument("--floor-contact-weight", type=float, default=0.1)
    parser.add_argument("--angular-weight", type=float, default=1.0)
    args = parser.parse_args()
    seed_all(42)
    device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = prepare(payload["train"])
    validation = prepare(payload["validation"])
    state = torch.load(args.pretrained, map_location=device, weights_only=False)
    frames = train["token"].shape[1]
    condition_dim = train["condition"].shape[-1] + 5
    model = initialize_from_shared(state, condition_dim, frames, device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    _, abar = cosine_schedule(30, device)
    noise_generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    contact_index = train["object_contact"].any(1).nonzero().flatten()
    free_index = (~train["object_contact"].any(1)).nonzero().flatten()
    contact_count = args.batch // 2
    free_count = args.batch - contact_count
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0
    started = time.time()
    keys = ("loss", "x0", "trajectory", "interaction", "floor_contact", "angular")
    running = {key: 0.0 for key in keys}

    for step_index in range(1, args.steps + 1):
        ci = contact_index[torch.randint(
            len(contact_index), (contact_count,), generator=index_generator,
        )]
        fi = free_index[torch.randint(
            len(free_index), (free_count,), generator=index_generator,
        )]
        index = torch.cat((ci, fi))[torch.randperm(args.batch, generator=index_generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean = ((batch["token"] - state["token_mean"].to(device))
                 / state["token_scale"].to(device))
        dropped = ((torch.rand(args.batch, generator=index_generator) < args.null_fraction)
                   & batch["support_episode"].cpu()).to(device)
        plan = batch["support_condition"].clone()
        plan[dropped] = null_plan_like(plan[dropped])
        condition = normalized_condition(batch, state, device, plan)
        diffusion_step = torch.randint(
            30, (args.batch,), device=device, generator=noise_generator,
        )
        noise = torch.randn(clean.shape, device=device, generator=noise_generator)
        a = abar[diffusion_step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model_call(model, noisy, diffusion_step, condition, batch).clamp(-6, 6)
        x0 = (prediction - clean).square().mean()
        token = prediction * state["token_scale"].to(device) + state["token_mean"].to(device)
        chart_active = batch["physics_rest"] & ~dropped[:, None]
        com, rotation, clearance = decode_support_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["support_condition"][..., :3],
            chart_active,
        )
        valid = batch["valid"].to(com.dtype)
        frame_error = (
            ((com - batch["com"]) / batch["radius"][:, None, None]).square().sum(-1)
            + rotation_geodesic(rotation, batch["rotation"]).square()
        )
        trajectory = (frame_error * valid).sum() / valid.sum().clamp_min(1)
        interaction_mask = (batch["object_contact"] & batch["valid"]).to(com.dtype)
        interaction = ((frame_error * interaction_mask).sum()
                       / interaction_mask.sum().clamp_min(1))
        floor_contact = batch["physics_contact"] & batch["valid"]
        floor_contact_loss = ((clearance / 0.02).square() * floor_contact).sum()
        floor_contact_loss = floor_contact_loss / floor_contact.sum().clamp_min(1)
        previous_rotation = torch.cat((batch["observed_rotation"][:, None], rotation[:, :-1]), 1)
        target_previous = torch.cat((batch["observed_rotation"][:, None], batch["rotation"][:, :-1]), 1)
        predicted_step = rotation_geodesic(previous_rotation, rotation)
        target_step = rotation_geodesic(target_previous, batch["rotation"])
        rest = batch["physics_rest"] & batch["valid"]
        angular = (((predicted_step - target_step).square()) * rest).sum()
        angular = angular / rest.sum().clamp_min(1)
        loss = (x0 + args.trajectory_weight * trajectory
                + args.interaction_weight * interaction
                + args.floor_contact_weight * floor_contact_loss
                + args.angular_weight * angular)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        values = {"loss": loss, "x0": x0, "trajectory": trajectory,
                  "interaction": interaction, "floor_contact": floor_contact_loss,
                  "angular": angular}
        for key, value in values.items():
            running[key] += float(value.detach())

        if step_index % args.check_every:
            continue
        held = validation_x0(model, validation, state, abar, args.batch, device)
        improved = held["balanced"] < best - args.minimum_delta
        if improved:
            best, stale = held["balanced"], 0
        else:
            stale += 1
        metrics = {
            "step": step_index,
            **{f"validation_x0_{key}": value for key, value in held.items()},
            "best_validation_x0_balanced": best, "plateau_checks": stale,
            "improved": improved, "elapsed_minutes": (time.time() - started) / 60,
            **{f"train_{key}": value / args.check_every for key, value in running.items()},
        }
        curve.append(metrics)
        print(json.dumps(metrics), flush=True)
        checkpoint = {
            "model": model.state_dict(), "curve": curve, "args": vars(args),
            "token_mean": state["token_mean"].cpu(),
            "token_scale": state["token_scale"].cpu(),
            "condition_mean": state["condition_mean"].cpu(),
            "condition_scale": state["condition_scale"].cpu(),
            "train_rows": len(train["token"]),
            "validation_rows": len(validation["token"]),
            "architecture": "hierarchical_multiobject_scene_adapter_v1",
            "sealed_test_used": False,
        }
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
        if improved:
            torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({
            "probe": "generic_boundary_g1_scene_adapter", "curve": curve,
            "best_step": min(curve, key=lambda row: row["validation_x0_balanced"])["step"],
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
