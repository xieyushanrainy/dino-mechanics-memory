#!/usr/bin/env python3
"""G2: learn scene corrections while freezing the proven floor generator."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.support_core import decode_support_chart
from experiments.kubric_clearance_diffusion_v1.train_shared_support import (
    normalized_condition,
    null_plan_like,
)

from .model import (
    initialize_contact_timing_from_shared,
    initialize_protected_from_shared,
    initialize_rest_masked_from_shared,
    initialize_tangential_from_shared,
    initialize_temporal_from_shared,
)
from .train_scene_adapter import prepare


def protected_call(model, noisy, step, condition, batch, return_gate=False):
    return model(
        noisy, step, condition, batch["collider_token"], batch["collider_mask"],
        batch["scene_points"], batch["scene_point_mask"],
        batch["scene_object_mask"], return_gate=return_gate,
    )


@torch.no_grad()
def validation(model, data, state, abar, batch_size, device, contact_timing=False):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(314159)
    sums = {"all": 0.0, "contact": 0.0, "no_contact": 0.0, "null_drift": 0.0,
            "contact_bce": 0.0, "contact_tp": 0.0, "contact_fp": 0.0,
            "contact_fn": 0.0}
    counts = {key: 0 for key in sums}
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device)
                 for key, value in data.items()}
        clean = ((batch["token"] - state["token_mean"].to(device))
                 / state["token_scale"].to(device))
        step = torch.randint(len(abar), (len(clean),), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        oracle = normalized_condition(batch, state, device, batch["support_condition"])
        returned = protected_call(
            model, noisy, step, oracle, batch, return_gate=contact_timing,
        )
        if contact_timing:
            prediction, _, contact_logit = returned
            target = batch["object_contact"].to(contact_logit.dtype)
            contact_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                contact_logit, target, reduction="sum", pos_weight=torch.tensor(8.0, device=device),
            )
            predicted = contact_logit.sigmoid() >= 0.5
            truth = batch["object_contact"]
            sums["contact_bce"] += float(contact_bce); counts["contact_bce"] += truth.numel()
            sums["contact_tp"] += int((predicted & truth).sum()); counts["contact_tp"] += 1
            sums["contact_fp"] += int((predicted & ~truth).sum()); counts["contact_fp"] += 1
            sums["contact_fn"] += int((~predicted & truth).sum()); counts["contact_fn"] += 1
        else:
            prediction = returned
        prediction = prediction.clamp(-6, 6)
        error = (prediction - clean).square().mean((1, 2))
        contact = batch["object_contact"].any(1)
        for key, mask in (("all", torch.ones_like(contact)), ("contact", contact),
                          ("no_contact", ~contact)):
            sums[key] += float((error * mask).sum()); counts[key] += int(mask.sum())
        null = normalized_condition(
            batch, state, device, null_plan_like(batch["support_condition"]),
        )
        predicted_null = protected_call(model, noisy, step, null, batch)
        teacher_null = model.base(noisy, step, null)
        drift = (predicted_null - teacher_null).square().mean((1, 2))
        sums["null_drift"] += float(drift.sum()); counts["null_drift"] += len(drift)
    model.train(); model.base.eval()
    means = {key: sums[key] / max(counts[key], 1) for key in sums}
    if contact_timing:
        tp, fp, fn = sums["contact_tp"], sums["contact_fp"], sums["contact_fn"]
        means["contact_precision"] = tp / max(tp + fp, 1)
        means["contact_recall"] = tp / max(tp + fn, 1)
    means["balanced"] = 0.5 * (means["contact"] + means["no_contact"])
    means["objective"] = (means["balanced"] + means["null_drift"]
                          + (0.02 * means["contact_bce"] if contact_timing else 0))
    return means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/kubric_generic_boundary_v1/G0_scene_cloud_cache.pt")
    parser.add_argument("--pretrained", default="runs/kubric_shared_support_diffusion_v1/full_plateau_best.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--minimum-steps", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--minimum-delta", type=float, default=1e-4)
    parser.add_argument("--interaction-weight", type=float, default=0.5)
    parser.add_argument("--free-preserve-weight", type=float, default=1.0)
    parser.add_argument("--proposal-preserve-weight", type=float, default=2.0)
    parser.add_argument("--gate-weight", type=float, default=0.1)
    parser.add_argument("--temporal-geometry", action="store_true")
    parser.add_argument("--contact-timing", action="store_true")
    parser.add_argument("--contact-plan-weight", type=float, default=0.2)
    parser.add_argument("--tangential-only", action="store_true")
    parser.add_argument("--rest-masked-tangential", action="store_true")
    parser.add_argument("--disable-object-proxies", action="store_true")
    args = parser.parse_args()
    seed_all(42); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, held = prepare(payload["train"]), prepare(payload["validation"])
    if args.disable_object_proxies:
        # Slot zero is the analytic floor. Moving neighbours must be represented
        # only by their observed point clouds in this ablation/deployment mode.
        train["collider_mask"][:, 1:] = False
        held["collider_mask"][:, 1:] = False
    state = torch.load(args.pretrained, map_location=device, weights_only=False)
    frames = train["token"].shape[1]
    condition_dim = train["condition"].shape[-1] + 5
    if args.rest_masked_tangential:
        initializer = initialize_rest_masked_from_shared
    elif args.tangential_only:
        initializer = initialize_tangential_from_shared
    elif args.contact_timing:
        initializer = initialize_contact_timing_from_shared
    elif args.temporal_geometry:
        initializer = initialize_temporal_from_shared
    else:
        initializer = initialize_protected_from_shared
    model = initializer(state, condition_dim, frames, device)
    model.train(); model.base.eval()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    _, abar = cosine_schedule(30, device)
    noise_generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    contact_index = train["object_contact"].any(1).nonzero().flatten()
    free_index = (~train["object_contact"].any(1)).nonzero().flatten()
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0
    started = time.time()
    names = ("loss", "x0", "trajectory", "interaction", "floor_contact",
             "angular", "free_preserve", "proposal_preserve", "gate")
    running = {key: 0.0 for key in names}

    for step_index in range(1, args.steps + 1):
        half = args.batch // 2
        index = torch.cat((
            contact_index[torch.randint(len(contact_index), (half,), generator=index_generator)],
            free_index[torch.randint(len(free_index), (args.batch - half,), generator=index_generator)],
        ))
        index = index[torch.randperm(args.batch, generator=index_generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean = ((batch["token"] - state["token_mean"].to(device))
                 / state["token_scale"].to(device))
        condition = normalized_condition(
            batch, state, device, batch["support_condition"],
        )
        step = torch.randint(30, (args.batch,), device=device, generator=noise_generator)
        noise = torch.randn(clean.shape, device=device, generator=noise_generator)
        a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        returned = protected_call(
            model, noisy, step, condition, batch, return_gate=True,
        )
        if args.contact_timing:
            prediction, gate_logit, contact_logit = returned
            contact_target = batch["object_contact"].to(contact_logit.dtype)
            contact_plan = torch.nn.functional.binary_cross_entropy_with_logits(
                contact_logit, contact_target,
                pos_weight=torch.tensor(8.0, device=device),
            )
        else:
            prediction, gate_logit = returned
            contact_plan = torch.zeros((), device=device)
        prediction = prediction.clamp(-6, 6)
        x0 = (prediction - clean).square().mean()
        token = prediction * state["token_scale"].to(device) + state["token_mean"].to(device)
        com, rotation, clearance = decode_support_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["support_condition"][..., :3],
            batch["physics_rest"],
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
        floor_loss = ((clearance / 0.02).square() * floor_contact).sum()
        floor_loss = floor_loss / floor_contact.sum().clamp_min(1)
        previous_rotation = torch.cat((batch["observed_rotation"][:, None], rotation[:, :-1]), 1)
        target_previous = torch.cat((batch["observed_rotation"][:, None], batch["rotation"][:, :-1]), 1)
        predicted_step = rotation_geodesic(previous_rotation, rotation)
        target_step = rotation_geodesic(target_previous, batch["rotation"])
        rest = batch["physics_rest"] & batch["valid"]
        angular = ((predicted_step - target_step).square() * rest).sum()
        angular = angular / rest.sum().clamp_min(1)
        with torch.no_grad():
            teacher = model.base(noisy, step, condition)
        free = (~batch["object_contact"].any(1)).to(prediction.dtype)
        free_error = (prediction - teacher).square().mean((1, 2))
        free_preserve = (free_error * free).sum() / free.sum().clamp_min(1)
        null_condition = normalized_condition(
            batch, state, device, null_plan_like(batch["support_condition"]),
        )
        predicted_null = protected_call(model, noisy, step, null_condition, batch)
        with torch.no_grad():
            teacher_null = model.base(noisy, step, null_condition)
        proposal_preserve = (predicted_null - teacher_null).square().mean()
        gate_target = batch["object_contact"].any(1).to(gate_logit.dtype)
        gate = torch.nn.functional.binary_cross_entropy_with_logits(gate_logit, gate_target)
        loss = (x0 + 0.1 * trajectory + args.interaction_weight * interaction
                + 0.1 * floor_loss + angular
                + args.free_preserve_weight * free_preserve
                + args.proposal_preserve_weight * proposal_preserve
                + args.gate_weight * gate
                + args.contact_plan_weight * contact_plan)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0); optimizer.step()
        values = {"loss": loss, "x0": x0, "trajectory": trajectory,
                  "interaction": interaction, "floor_contact": floor_loss,
                  "angular": angular, "free_preserve": free_preserve,
                  "proposal_preserve": proposal_preserve, "gate": gate}
        for key, value in values.items(): running[key] += float(value.detach())

        if step_index % args.check_every:
            continue
        metrics = validation(
            model, held, state, abar, args.batch, device, args.contact_timing,
        )
        improved = metrics["objective"] < best - args.minimum_delta
        if improved: best, stale = metrics["objective"], 0
        else: stale += 1
        row = {
            "step": step_index,
            **{f"validation_{key}": value for key, value in metrics.items()},
            "best_validation_objective": best, "plateau_checks": stale,
            "improved": improved, "elapsed_minutes": (time.time() - started) / 60,
            **{f"train_{key}": value / args.check_every for key, value in running.items()},
        }
        curve.append(row); print(json.dumps(row), flush=True)
        checkpoint = {
            "model": model.state_dict(), "curve": curve, "args": vars(args),
            "token_mean": state["token_mean"].cpu(), "token_scale": state["token_scale"].cpu(),
            "condition_mean": state["condition_mean"].cpu(),
            "condition_scale": state["condition_scale"].cpu(),
            "architecture": ("protected_rest_masked_tangential_residual_v1"
                             if args.rest_masked_tangential else
                             "protected_tangential_multiobject_residual_v1"
                             if args.tangential_only else
                             "protected_contact_timing_residual_v1"
                             if args.contact_timing else
                             "protected_temporal_multiobject_residual_v1"
                             if args.temporal_geometry else
                             "protected_gated_multiobject_residual_v1"),
            "train_rows": len(train["token"]), "validation_rows": len(held["token"]),
            "sealed_test_used": False,
        }
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({
            "probe": "generic_boundary_g2_protected_residual", "curve": curve,
            "best_step": min(curve, key=lambda item: item["validation_objective"])["step"],
            "stopped_for_plateau": False, "sealed_test_used": False,
        }, indent=2) + "\n")
        running = {key: 0.0 for key in running}
        if step_index >= args.minimum_steps and stale >= args.patience: break

    report = json.loads(output.read_text())
    report.update({"stopped_for_plateau": stale >= args.patience,
                   "final_step": curve[-1]["step"],
                   "elapsed_minutes": curve[-1]["elapsed_minutes"]})
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
