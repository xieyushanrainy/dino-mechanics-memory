#!/usr/bin/env python3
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
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like
from experiments.kubric_clearance_diffusion_v1.train_support_conditioned import add_support_labels

from .core import decode_boundary_chart, encode_boundary_chart, plane_features, signed_plane_minimum
from .model import initialize_from_floor, initialize_protected_from_floor


def prepare(rows):
    data = encode_boundary_chart(add_support_labels(stack(rows, True)))
    data["plane_features"] = plane_features(data)
    data["is_box"] = torch.tensor(["__box__" in row["scene"] for row in rows])
    return data


def normalized_condition(batch, state, device, plan):
    base = ((batch["condition"] - state["condition_mean"].to(device))
            / state["condition_scale"].to(device))
    return torch.cat((base, plan), -1)


def rest_motion_terms(com, batch):
    """Learn the seated anti-slide behaviour inside the denoised trajectory.

    This is the diffusion analogue of ``unified_contact_loss``'s successful
    rest-velocity and late-drift terms.  It does not alter a rollout after
    sampling: gradients act on the denoiser's clean trajectory estimate.
    """
    previous = torch.cat((batch["observed_com"][:, None], com[:, :-1]), 1)
    velocity = (com - previous) / batch["radius"][:, None, None].clamp_min(1e-6)
    rest = batch["physics_rest"] & batch["valid"]

    # A plane can support gravity only when its inward normal has a positive
    # vertical component.  The realistic corpus is Z-up; walls therefore do
    # not masquerade as the surface that should arrest tangential sliding.
    normal = torch.nn.functional.normalize(
        batch["physics_boundary_normal"], dim=-1, eps=1e-8,
    )
    support_score = normal[..., 2].masked_fill(~batch["physics_boundary_mask"], -torch.inf)
    support_index = support_score.argmax(-1)
    support_normal = normal[
        torch.arange(len(com), device=com.device), support_index,
    ][:, None]
    normal_velocity = (velocity * support_normal).sum(-1, keepdim=True) * support_normal
    tangential_velocity = velocity - normal_velocity

    rest_weight = rest[..., None].to(com.dtype)
    divisor = rest_weight.sum().clamp_min(1)
    tangent = torch.nn.functional.smooth_l1_loss(
        tangential_velocity, torch.zeros_like(tangential_velocity),
        reduction="none", beta=0.005,
    )
    tangent = (tangent * rest_weight).sum() / divisor

    # Penalise accumulated creep, not only frame-local speed.  Anchor each
    # episode at its first persistent rest frame and measure in-plane drift.
    first = rest.to(torch.int64).argmax(-1)
    anchor = com[torch.arange(len(com), device=com.device), first]
    displacement = (com - anchor[:, None]) / batch["radius"][:, None, None].clamp_min(1e-6)
    normal_displacement = (
        (displacement * support_normal).sum(-1, keepdim=True) * support_normal
    )
    tangential_displacement = displacement - normal_displacement
    drift = torch.nn.functional.smooth_l1_loss(
        tangential_displacement, torch.zeros_like(tangential_displacement),
        reduction="none", beta=0.01,
    )
    drift = (drift * rest_weight).sum() / divisor
    return tangent, drift


def support_stability_terms(
    rotation, batch, active, directions=16, contact_band=0.02,
    support_temperature=0.01, target_margin=0.02,
):
    """Differentiable support-polygon margin for diffusion training.

    For each tangent direction ``u``, a COM-centred contact patch supports the
    body only if ``max_i u·p_i >= 0``.  Requiring a small positive margin avoids
    merely balancing on an edge.  A soft contact assignment and soft extremum
    keep gradients flowing to rotation.  The caller activates this on null-plan
    predictions, where rotation can still change the proposed support face.
    """
    normal = torch.nn.functional.normalize(
        batch["physics_boundary_normal"], dim=-1, eps=1e-8,
    )
    support_score = normal[..., 2].masked_fill(~batch["physics_boundary_mask"], -torch.inf)
    support_index = support_score.argmax(-1)
    n = normal[torch.arange(len(rotation), device=rotation.device), support_index]

    helper_x = torch.tensor([1.0, 0.0, 0.0], device=rotation.device, dtype=rotation.dtype)
    helper_y = torch.tensor([0.0, 1.0, 0.0], device=rotation.device, dtype=rotation.dtype)
    helper = helper_x.expand_as(n).clone()
    helper = torch.where((n[:, :1].abs() > 0.9), helper_y.expand_as(n), helper)
    tangent_u = torch.nn.functional.normalize(torch.cross(n, helper, dim=-1), dim=-1)
    tangent_v = torch.cross(n, tangent_u, dim=-1)
    theta = torch.arange(directions, device=rotation.device, dtype=rotation.dtype)
    theta = theta * (2 * torch.pi / directions)
    tangent_direction = (
        tangent_u[:, None] * torch.cos(theta)[None, :, None]
        + tangent_v[:, None] * torch.sin(theta)[None, :, None]
    )

    rotated = torch.einsum("bni,btij->btnj", batch["physics_reference"], rotation)
    scaled = rotated / batch["radius"][:, None, None, None].clamp_min(1e-6)
    height = torch.einsum("btnj,bj->btn", scaled, n)
    relative_height = height - height.amin(-1, keepdim=True)
    projection = torch.einsum("btnj,bkj->btnk", scaled, tangent_direction)

    # Direction-dependent soft extremum over points near the support plane.
    logits = projection / support_temperature
    logits = logits - 0.5 * (relative_height[..., None] / contact_band).square()
    weight = torch.softmax(logits, dim=2)
    directional_support = (weight * projection).sum(2)
    minimum_margin = directional_support.amin(-1)
    penalty = torch.nn.functional.softplus(
        (target_margin - directional_support) / support_temperature,
    ) * support_temperature
    frame_weight = active[..., None].to(rotation.dtype)
    divisor = frame_weight.sum().clamp_min(1) * directions
    loss = (penalty * frame_weight).sum() / divisor
    active_count = active.sum().clamp_min(1)
    unstable = ((minimum_margin < 0) & active).sum() / active_count
    mean_margin = (minimum_margin * active).sum() / active_count
    return loss, mean_margin.detach(), unstable.detach()


@torch.no_grad()
def validation_objective(model, data, state, abar, batch_size, device):
    model.eval(); generator = torch.Generator(device=device).manual_seed(314159)
    totals = {"x0": 0.0, "floor_x0": 0.0, "box_x0": 0.0, "box_gap": 0.0,
              "box_rest_tangent": 0.0, "box_rest_drift": 0.0}
    counts = {"all": 0, "floor": 0, "box": 0}
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        clean = ((batch["token"] - state["token_mean"].to(device))
                 / state["token_scale"].to(device))
        step = torch.randint(len(abar), (len(clean),), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        plan = batch["support_condition"]
        condition = normalized_condition(batch, state, device, plan)
        prediction = model(
            noisy, step, condition, batch["plane_features"], batch["physics_boundary_mask"],
        ).clamp(-6, 6)
        per = (prediction - clean).square().mean((1, 2))
        token = prediction * state["token_scale"].to(device) + state["token_mean"].to(device)
        com, rotation, _ = decode_boundary_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["physics_boundary_mask"],
            batch["support_condition"][..., :3], batch["physics_rest"],
        )
        gap = signed_plane_minimum(
            com, rotation, batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["physics_boundary_mask"], batch["radius"],
        ).amin(-1)
        box = batch["is_box"]
        totals["x0"] += float(per.sum()); counts["all"] += len(per)
        if (~box).any():
            totals["floor_x0"] += float(per[~box].sum()); counts["floor"] += int((~box).sum())
        if box.any():
            totals["box_x0"] += float(per[box].sum()); counts["box"] += int(box.sum())
            totals["box_gap"] += float(torch.relu(-gap[box]).amax(-1).sum())
            tangent, drift = rest_motion_terms(
                com[box], {key: value[box] for key, value in batch.items()},
            )
            totals["box_rest_tangent"] += float(tangent) * int(box.sum())
            totals["box_rest_drift"] += float(drift) * int(box.sum())
    model.train()
    return {
        "validation_x0": totals["x0"] / counts["all"],
        "validation_floor_x0": totals["floor_x0"] / counts["floor"],
        "validation_box_x0": totals["box_x0"] / counts["box"],
        "validation_box_max_penetration": totals["box_gap"] / counts["box"],
        "validation_box_rest_tangent": totals["box_rest_tangent"] / counts["box"],
        "validation_box_rest_drift": totals["box_rest_drift"] / counts["box"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--pretrained", default="runs/realistic_floor_support_diffusion_v1/R3_shared_plateau_best.pt")
    parser.add_argument("--output", default="runs/realistic_box_support_diffusion_v1/B1_fixed.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--minimum-steps", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--minimum-delta", type=float, default=2e-4)
    parser.add_argument("--null-fraction", type=float, default=0.5)
    parser.add_argument("--trajectory-weight", type=float, default=0.1)
    parser.add_argument("--contact-weight", type=float, default=0.2)
    parser.add_argument("--angular-weight", type=float, default=1.0)
    parser.add_argument("--rest-tangent-weight", type=float, default=0.0)
    parser.add_argument("--rest-drift-weight", type=float, default=0.0)
    parser.add_argument("--stability-weight", type=float, default=0.0)
    parser.add_argument("--stability-margin", type=float, default=0.02)
    parser.add_argument("--protected", action="store_true")
    parser.add_argument("--resume", default="")
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = prepare(payload["train"]); validation = prepare(payload["validation"])
    state = torch.load(args.pretrained, map_location=device, weights_only=False)
    frames = train["token"].shape[1]; condition_dim = train["condition"].shape[-1] + 5
    initializer = initialize_protected_from_floor if args.protected else initialize_from_floor
    model = initializer(state, condition_dim, frames, device); model.train()
    if args.resume:
        resumed = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    _, abar = cosine_schedule(30, device)
    noise_generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    floor_index = (~train["is_box"]).nonzero().flatten()
    box_index = train["is_box"].nonzero().flatten()
    half = args.batch // 2
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0
    started = time.time()
    running = {key: 0.0 for key in (
        "loss", "x0", "trajectory", "contact", "angular", "rest_tangent", "rest_drift",
        "stability", "support_margin", "support_unstable",
    )}
    for step_index in range(1, args.steps + 1):
        if args.protected:
            index = box_index[torch.randint(len(box_index), (args.batch,), generator=index_generator)]
        else:
            fi = floor_index[torch.randint(len(floor_index), (half,), generator=index_generator)]
            bi = box_index[torch.randint(len(box_index), (args.batch - half,), generator=index_generator)]
            index = torch.cat((fi, bi))[torch.randperm(args.batch, generator=index_generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean = ((batch["token"] - state["token_mean"].to(device))
                 / state["token_scale"].to(device))
        dropped = (torch.rand(args.batch, generator=index_generator) < args.null_fraction).to(device)
        plan = batch["support_condition"].clone(); plan[dropped] = null_plan_like(plan[dropped])
        condition = normalized_condition(batch, state, device, plan)
        diffusion_step = torch.randint(30, (args.batch,), device=device, generator=noise_generator)
        noise = torch.randn(clean.shape, device=device, generator=noise_generator)
        a = abar[diffusion_step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(
            noisy, diffusion_step, condition, batch["plane_features"],
            batch["physics_boundary_mask"],
        ).clamp(-6, 6)
        x0 = (prediction - clean).square().mean()
        token = prediction * state["token_scale"].to(device) + state["token_mean"].to(device)
        chart_active = batch["physics_rest"] & ~dropped[:, None]
        com, rotation, _ = decode_boundary_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["physics_boundary_mask"],
            batch["support_condition"][..., :3], chart_active,
        )
        valid = batch["valid"].to(com.dtype)
        trajectory = ((((com - batch["com"]) / batch["radius"][:, None, None]).square().sum(-1)
                       + rotation_geodesic(rotation, batch["rotation"]).square()) * valid).sum()
        trajectory = trajectory / valid.sum().clamp_min(1)
        gap = signed_plane_minimum(
            com, rotation, batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], batch["physics_boundary_mask"], batch["radius"],
        ).amin(-1)
        contact_mask = batch["physics_contact"] & batch["valid"]
        contact = (gap.square() * contact_mask).sum() / contact_mask.sum().clamp_min(1)
        previous_rotation = torch.cat((batch["observed_rotation"][:, None], rotation[:, :-1]), 1)
        target_previous = torch.cat((batch["observed_rotation"][:, None], batch["rotation"][:, :-1]), 1)
        predicted_step = rotation_geodesic(previous_rotation, rotation)
        target_step = rotation_geodesic(target_previous, batch["rotation"])
        rest = batch["physics_rest"] & batch["valid"]
        angular = ((predicted_step - target_step).square() * rest).sum() / rest.sum().clamp_min(1)
        rest_tangent, rest_drift = rest_motion_terms(com, batch)
        # The conditioned branch is already placed on a discrete support face
        # by the native chart.  Train support-face proposal on the null branch,
        # whose terminal rotation determines the deployable face choice.
        stability_active = rest & dropped[:, None]
        stability, support_margin, support_unstable = support_stability_terms(
            rotation, batch, stability_active, target_margin=args.stability_margin,
        )
        loss = (x0 + args.trajectory_weight * trajectory
                + args.contact_weight * contact + args.angular_weight * angular
                + args.rest_tangent_weight * rest_tangent
                + args.rest_drift_weight * rest_drift
                + args.stability_weight * stability)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        for key, value in {"loss": loss, "x0": x0, "trajectory": trajectory,
                           "contact": contact, "angular": angular,
                           "rest_tangent": rest_tangent, "rest_drift": rest_drift,
                           "stability": stability, "support_margin": support_margin,
                           "support_unstable": support_unstable}.items():
            running[key] += float(value.detach())
        if step_index % args.check_every:
            continue
        metrics = validation_objective(model, validation, state, abar, args.batch, device)
        objective = metrics["validation_box_x0"] + 0.25 * metrics["validation_floor_x0"]
        improved = objective < best - args.minimum_delta
        if improved: best, stale = objective, 0
        else: stale += 1
        metrics.update({
            "step": step_index, "selection_objective": objective,
            "best_selection_objective": best, "plateau_checks": stale,
            "improved": improved, "elapsed_minutes": (time.time() - started) / 60,
            **{f"train_{key}": value / args.check_every for key, value in running.items()},
        })
        curve.append(metrics); print(json.dumps(metrics), flush=True)
        checkpoint = {
            "model": model.state_dict(), "curve": curve, "args": vars(args),
            "token_mean": state["token_mean"].cpu(), "token_scale": state["token_scale"].cpu(),
            "condition_mean": state["condition_mean"].cpu(),
            "condition_scale": state["condition_scale"].cpu(),
            "architecture": ("protected_boundary_residual_v2" if args.protected
                             else "boundary_native_shared_support_v1"),
            "sealed_test_used": False,
        }
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({
            "experiment": "B1_fixed_boundary_transfer", "curve": curve,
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
