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
from experiments.diffusion_rigid_trace_v1.core import (
    TemporalDenoiser,
    cosine_schedule,
    decode_increments,
)
from experiments.diffusion_rigid_trace_v1.train_kubric import stack

from .core import (
    ContextDenoiser,
    boundary_tokens,
    contact_labels,
    sample_context_ddim,
)

DEG = 180.0 / math.pi


class SplitClearanceDenoiser(torch.nn.Module):
    """Frozen pose diffusion plus a contact/geometry-conditioned clearance head."""

    channels = 7

    def __init__(self, pose: TemporalDenoiser, clearance: ContextDenoiser):
        super().__init__()
        self.pose = pose
        self.clearance = clearance
        for parameter in self.pose.parameters():
            parameter.requires_grad_(False)

    def forward(self, noisy, step, condition, planes, plane_mask, contact):
        with torch.no_grad():
            pose_noise = self.pose(noisy[..., :6], step, condition)
        clearance_contact = torch.cat((contact, noisy[..., :6]), -1)
        clearance_noise = self.clearance(
            noisy[..., 6:], step, condition, planes, plane_mask, clearance_contact
        )
        return torch.cat((pose_noise, clearance_noise), -1)


class MultiClearanceDenoiser(torch.nn.Module):
    """Frozen pose diffusion plus six coupled per-plane clearance channels."""

    channels = 12

    def __init__(self, pose: TemporalDenoiser, clearance: ContextDenoiser):
        super().__init__()
        self.pose = pose
        self.clearance = clearance
        for parameter in self.pose.parameters():
            parameter.requires_grad_(False)

    def forward(self, noisy, step, condition, planes, plane_mask, contact):
        with torch.no_grad():
            pose_noise = self.pose(noisy[..., :6], step, condition)
        clearance_contact = torch.cat((contact, noisy[..., :6]), -1)
        clearance_noise = self.clearance(
            noisy[..., 6:], step, condition, planes, plane_mask, clearance_contact
        )
        return torch.cat((pose_noise, clearance_noise), -1)


def geometry_minimum(
    com: torch.Tensor, rotation: torch.Tensor, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-plane and closest signed clearance in radius units; accepts [B,S,T]."""
    position = com[..., None, :] + torch.einsum(
        "bni,bstij->bstnj", batch["physics_reference"], rotation
    )
    normal = torch.nn.functional.normalize(batch["physics_boundary_normal"], dim=-1)
    relative = position[..., None, :] - batch["physics_boundary_point"][:, None, None, None]
    distance = (relative * normal[:, None, None, None]).sum(-1)
    plane = distance.amin(3) / batch["radius"][:, None, None, None].clamp_min(1e-6)
    plane = plane.masked_fill(~batch["physics_boundary_mask"][:, None, None], torch.inf)
    return plane, plane.amin(-1)


def clearance_latent(data: dict[str, torch.Tensor], all_frames: bool) -> torch.Tensor:
    """Bounded-logit GT clearance in the selected one-plane coordinate chart."""
    position = data["com"][:, :, None] + torch.einsum(
        "bni,btij->btnj", data["physics_reference"], data["rotation"]
    )
    normal = torch.nn.functional.normalize(data["physics_boundary_normal"], dim=-1)
    relative = position[:, :, :, None] - data["physics_boundary_point"][:, None, None]
    plane = (relative * normal[:, None, None]).sum(-1).amin(2)
    plane = plane / data["radius"][:, None, None].clamp_min(1e-6)
    index = (data["clearance_label"] - 1).clamp_min(0)
    chosen = plane.gather(-1, index[..., None]).squeeze(-1)
    maximum = 2.0 if all_frames else 0.02
    fraction = (chosen.clamp(0, maximum) / maximum).clamp(1e-3, 1 - 1e-3)
    latent = torch.logit(fraction)
    return torch.where(data["clearance_label"] > 0, latent, torch.zeros_like(latent))


def apply_single_plane_clearance(
    com: torch.Tensor,
    rotation: torch.Tensor,
    clearance: torch.Tensor,
    labels: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Decode contact-frame normal COM coordinate from rotation and clearance."""
    plane, _ = geometry_minimum(com, rotation, batch)
    index = (labels - 1).clamp_min(0)
    current = plane.gather(-1, index[..., None]).squeeze(-1)
    normal = torch.nn.functional.normalize(batch["physics_boundary_normal"], dim=-1)
    chosen_normal = normal[:, None, None].expand(-1, labels.shape[1], labels.shape[2], -1, -1)
    chosen_normal = chosen_normal.gather(
        3, index[..., None, None].expand(-1, -1, -1, 1, 3)
    ).squeeze(3)
    shift = (clearance - current) * batch["radius"][:, None, None]
    return torch.where((labels > 0)[..., None], com + shift[..., None] * chosen_normal, com)


def apply_multi_plane_clearance(
    com: torch.Tensor,
    rotation: torch.Tensor,
    clearance: torch.Tensor,
    selected: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Decode COM by simultaneously satisfying all selected plane clearances."""
    plane, _ = geometry_minimum(com, rotation, batch)
    normal = torch.nn.functional.normalize(batch["physics_boundary_normal"], dim=-1)
    sample_count = com.shape[1]
    matrix = normal[:, None].expand(-1, sample_count, -1, -1)
    matrix = matrix * selected[..., None].to(matrix.dtype)
    inverse = torch.linalg.pinv(matrix)
    rhs = torch.where(selected[:, :, None], clearance - plane, torch.zeros_like(clearance))
    delta = torch.einsum("bsik,bstk->bsti", inverse, rhs)
    return com + delta * batch["radius"][:, None, None, None]


def prepare(data: dict[str, torch.Tensor], clearance: bool,
            clearance_all_frames: bool) -> dict[str, torch.Tensor]:
    data["contact_label"] = contact_labels(data)
    data["contact_token"] = torch.nn.functional.one_hot(
        data["contact_label"], 7
    ).to(torch.float32) * 2 - 1
    data["boundary_token"], data["boundary_mask"] = boundary_tokens(data)
    if clearance:
        if clearance_all_frames:
            counts = torch.stack(
                [(data["contact_label"] == index).sum(1) for index in range(1, 7)], 1
            )
            dominant = counts.argmax(1) + 1
            data["clearance_label"] = dominant[:, None].expand_as(data["contact_label"])
        else:
            data["clearance_label"] = data["contact_label"]
        data["clearance_latent"] = clearance_latent(data, clearance_all_frames)
        data["token"] = torch.cat((data["token"], data["clearance_latent"][..., None]), -1)
    return data


def prepare_multi(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    data = prepare(data, False, False)
    position = data["com"][:, :, None] + torch.einsum(
        "bni,btij->btnj", data["physics_reference"], data["rotation"]
    )
    normal = torch.nn.functional.normalize(data["physics_boundary_normal"], dim=-1)
    relative = position[:, :, :, None] - data["physics_boundary_point"][:, None, None]
    plane = (relative * normal[:, None, None]).sum(-1).amin(2)
    plane = plane / data["radius"][:, None, None].clamp_min(1e-6)
    active = ((plane <= 0.02) & data["physics_boundary_mask"][:, None]
              & data["valid"][:, :, None])
    selected = active.any(1) & data["physics_boundary_mask"]
    no_selection = ~selected.any(1)
    first_valid = data["physics_boundary_mask"].to(torch.int64).argmax(1)
    selected[no_selection, first_valid[no_selection]] = True
    fraction = (plane.clamp(0, 2.0) / 2.0).clamp(1e-3, 1 - 1e-3)
    latent = torch.logit(fraction)
    latent = torch.where(selected[:, None], latent, torch.zeros_like(latent))
    data["multi_contact_token"] = active.to(torch.float32) * 2 - 1
    data["clearance_plane_mask"] = selected
    data["token"] = torch.cat((data["token"], latent), -1)
    return data


@torch.no_grad()
def evaluate(model, data, token_mean, token_scale, condition_mean, condition_scale,
             args, device):
    model.eval()
    keys = ("best_rotation", "committed_rotation", "spike", "invalid_path_fraction",
            "false_floating", "rest_speed", "episode_has_valid_sample",
            "episode_has_joint_plausible_sample", "single_invalid_path_fraction",
            "single_joint_plausible_coverage")
    totals = {key: 0.0 for key in keys}
    count = single_count = 0
    generator = torch.Generator(device=device).manual_seed(1042)
    for start in range(0, len(data["token"]), args.eval_batch):
        end = min(start + args.eval_batch, len(data["token"]))
        batch = {key: value[start:end].to(device) for key, value in data.items()}
        size = end - start
        condition = (batch["condition"] - condition_mean) / condition_scale
        condition = condition[:, None].expand(-1, args.samples, -1).reshape(size * args.samples, -1)
        planes = batch["boundary_token"][:, None].expand(-1, args.samples, -1, -1).reshape(
            size * args.samples, 6, 7
        )
        plane_mask = batch["boundary_mask"][:, None].expand(-1, args.samples, -1).reshape(
            size * args.samples, 6
        )
        is_multi = getattr(args, "multi_clearance", False)
        contact_key = "multi_contact_token" if is_multi else "contact_token"
        contact_channels = 6 if is_multi else 7
        contact = batch[contact_key][:, None].expand(-1, args.samples, -1, -1).reshape(
            size * args.samples, args.frames, contact_channels
        )
        normalized = sample_context_ddim(
            model, condition, (size * args.samples, args.frames, model.channels),
            args.diffusion_steps, generator, planes, plane_mask, contact,
        )
        token = normalized * token_scale + token_mean
        pose_token = token[..., :6] + batch["prior_token"][:, None].expand(
            -1, args.samples, -1, -1
        ).reshape(size * args.samples, args.frames, 6)
        com, rotation = decode_increments(
            pose_token,
            batch["observed_rotation"][:, None].expand(-1, args.samples, -1, -1).reshape(-1, 3, 3),
            batch["observed_com"][:, None].expand(-1, args.samples, -1).reshape(-1, 3),
            batch["radius"][:, None].expand(-1, args.samples).reshape(-1), True,
        )
        com = com.reshape(size, args.samples, args.frames, 3)
        rotation = rotation.reshape(size, args.samples, args.frames, 3, 3)
        if getattr(args, "multi_clearance", False):
            desired = 2.0 * torch.sigmoid(
                token[..., 6:].reshape(size, args.samples, args.frames, 6)
            )
            selected = batch["clearance_plane_mask"][:, None].expand(
                -1, args.samples, -1
            )
            com = apply_multi_plane_clearance(com, rotation, desired, selected, batch)
        elif args.clearance:
            latent = token[..., 6].reshape(size, args.samples, args.frames)
            maximum = 2.0 if args.clearance_all_frames else 0.02
            desired = maximum * torch.sigmoid(latent)
            labels = batch["clearance_label"][:, None].expand(-1, args.samples, -1)
            com = apply_single_plane_clearance(com, rotation, desired, labels, batch)
        valid = batch["valid"][:, None]
        error = rotation_geodesic(rotation, batch["rotation"][:, None]) * DEG
        per_sample = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        totals["best_rotation"] += float(per_sample.min(1).values.sum())
        totals["committed_rotation"] += float(per_sample[:, 0].sum())
        predicted_step = rotation_geodesic(rotation[:, 0, 1:], rotation[:, 0, :-1]) * DEG
        truth_step = rotation_geodesic(batch["rotation"][:, 1:], batch["rotation"][:, :-1]) * DEG
        totals["spike"] += float((predicted_step.max(-1).values /
                                  truth_step.max(-1).values.clamp_min(1e-3) > 3).sum())
        plane, minimum = geometry_minimum(com, rotation, batch)
        maximum_penetration = torch.relu(-minimum).amax(-1)
        invalid = maximum_penetration > 0.01
        totals["invalid_path_fraction"] += float(invalid.float().mean(1).sum())
        totals["episode_has_valid_sample"] += float((~invalid).any(1).sum())
        if is_multi:
            # Every oracle-active plane must be seated. Taking the minimum over
            # planes lets floor contact hide a missed wall/corner contact.
            gt_multi = (batch["multi_contact_token"] > 0)[:, None] & valid[..., None]
            floating_rate = (
                ((plane > 0.02) & gt_multi).sum((-1, -2))
                / gt_multi.sum((-1, -2)).clamp_min(1)
            )
        else:
            gt_contact = batch["physics_contact"][:, None] & valid
            floating_rate = (
                ((minimum > 0.02) & gt_contact).sum(-1)
                / gt_contact.sum(-1).clamp_min(1)
            )
        totals["false_floating"] += float(floating_rate.mean(1).sum())
        previous = torch.cat((batch["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
                              com[:, :, :-1]), 2)
        speed = torch.linalg.vector_norm(com - previous, dim=-1) / batch["radius"][:, None, None]
        rest = batch["physics_rest"][:, None] & valid
        rest_speed = (speed * rest).sum(-1) / rest.sum(-1).clamp_min(1)
        totals["rest_speed"] += float(rest_speed.mean(1).sum())
        joint = (~invalid) & (floating_rate <= 0.1) & (rest_speed <= 0.02)
        totals["episode_has_joint_plausible_sample"] += float(joint.any(1).sum())
        truth_plane, _ = geometry_minimum(
            batch["com"][:, None], batch["rotation"][:, None], batch
        )
        active_count = (truth_plane[:, 0] <= 0.02).sum(-1)
        single = ~((active_count > 1) & valid[:, 0]).any(-1)
        if bool(single.any()):
            totals["single_invalid_path_fraction"] += float(invalid[single].float().mean(1).sum())
            totals["single_joint_plausible_coverage"] += float(joint[single].any(1).sum())
            single_count += int(single.sum())
        count += size
    model.train()
    result = {key: value / max(count, 1) for key, value in totals.items()}
    result["single_invalid_path_fraction"] = totals["single_invalid_path_fraction"] / max(single_count, 1)
    result["single_joint_plausible_coverage"] = totals["single_joint_plausible_coverage"] / max(single_count, 1)
    result["single_plane_episodes"] = single_count
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--check-every", type=int, default=5000)
    parser.add_argument("--clearance", action="store_true")
    parser.add_argument("--clearance-all-frames", action="store_true")
    parser.add_argument("--initialize-pose", default="")
    parser.add_argument("--split-clearance", action="store_true")
    parser.add_argument("--multi-clearance", action="store_true")
    args = parser.parse_args()

    seed_all(42)
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    if args.multi_clearance:
        args.clearance = True
        args.clearance_all_frames = True
    elif args.clearance_all_frames:
        args.clearance = True
    if args.multi_clearance:
        train = prepare_multi(stack(payload["train"], True))
        validation = prepare_multi(stack(payload["validation"], True))
    else:
        train = prepare(stack(payload["train"], True), args.clearance, args.clearance_all_frames)
        validation = prepare(
            stack(payload["validation"], True), args.clearance, args.clearance_all_frames
        )
    args.frames = train["token"].shape[1]
    token_mean = train["token"].mean((0, 1), keepdim=True).to(device)
    token_scale = train["token"].std((0, 1), keepdim=True).clamp_min(1e-3).to(device)
    condition_mean = train["condition"].mean(0, keepdim=True).to(device)
    condition_scale = train["condition"].std(0, keepdim=True).clamp_min(1e-3).to(device)
    if args.multi_clearance:
        if not args.initialize_pose:
            raise ValueError("multi clearance requires --initialize-pose")
        pose = TemporalDenoiser(6, train["condition"].shape[-1], args.frames,
                                args.width, args.blocks).to(device)
        source_payload = torch.load(args.initialize_pose, map_location=device, weights_only=False)
        pose.load_state_dict(source_payload["model"], strict=True)
        clearance_model = ContextDenoiser(
            6, train["condition"].shape[-1], args.frames,
            max(64, args.width // 2), max(3, args.blocks // 2),
            contact_channels=12, use_boundary_attention=True,
        ).to(device)
        model = MultiClearanceDenoiser(pose, clearance_model).to(device)
        print(f"loaded frozen pose denoiser from {args.initialize_pose}")
    elif args.split_clearance:
        if not args.clearance_all_frames or not args.initialize_pose:
            raise ValueError("split clearance requires --clearance-all-frames and --initialize-pose")
        pose = TemporalDenoiser(6, train["condition"].shape[-1], args.frames,
                                args.width, args.blocks).to(device)
        source_payload = torch.load(args.initialize_pose, map_location=device, weights_only=False)
        pose.load_state_dict(source_payload["model"], strict=True)
        clearance_model = ContextDenoiser(
            1, train["condition"].shape[-1], args.frames,
            max(64, args.width // 2), max(3, args.blocks // 2),
            contact_channels=13, use_boundary_attention=True,
        ).to(device)
        model = SplitClearanceDenoiser(pose, clearance_model).to(device)
        print(f"loaded frozen pose denoiser from {args.initialize_pose}")
    else:
        model = ContextDenoiser(
            train["token"].shape[-1], train["condition"].shape[-1], args.frames,
            args.width, args.blocks, contact_channels=7, use_boundary_attention=True,
        ).to(device)
    if args.initialize_pose and not args.split_clearance and not args.multi_clearance:
        source = torch.load(args.initialize_pose, map_location=device, weights_only=False)["model"]
        target = model.state_dict()
        copied = []
        for key, value in source.items():
            if key in target and value.shape == target[key].shape:
                target[key] = value
                copied.append(key)
        # Seven-channel clearance models can still inherit the six pose input
        # and output channels exactly.
        if model.channels == 7:
            target["input.weight"][:, :6] = source["input.weight"]
            target["input.weight"][:, 6].zero_()
            target["output.2.weight"][:6] = source["output.2.weight"]
            target["output.2.bias"][:6] = source["output.2.bias"]
        model.load_state_dict(target)
        torch.nn.init.zeros_(model.contact.weight)
        torch.nn.init.zeros_(model.contact.bias)
        print(f"initialized {len(copied)} exact tensors from {args.initialize_pose}")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=args.lr
    )
    _, abar = cosine_schedule(args.diffusion_steps, device)
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started, running, curve = time.time(), 0.0, []
    for step in range(args.steps):
        index = torch.randint(len(train["token"]), (args.batch,), generator=index_generator)
        clean = (train["token"][index].to(device) - token_mean) / token_scale
        condition = (train["condition"][index].to(device) - condition_mean) / condition_scale
        contact_key = "multi_contact_token" if args.multi_clearance else "contact_token"
        contact = train[contact_key][index].to(device)
        planes = train["boundary_token"][index].to(device)
        plane_mask = train["boundary_mask"][index].to(device)
        t = torch.randint(args.diffusion_steps, (args.batch,), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[t][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(noisy, t, condition, planes, plane_mask, contact)
        if args.multi_clearance:
            loss = (prediction[..., 6:] - noise[..., 6:]).square().mean()
        elif args.split_clearance:
            loss = (prediction[..., 6] - noise[..., 6]).square().mean()
        else:
            loss = (prediction - noise).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += float(loss.detach())
        if (step + 1) % args.check_every == 0 or step + 1 == args.steps:
            metrics = evaluate(model, validation, token_mean, token_scale,
                               condition_mean, condition_scale, args, device)
            metrics.update(step=step + 1, loss=running / min(args.check_every, step + 1),
                           elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics)
            print(json.dumps(metrics), flush=True)
            running = 0.0
    report = {
        "probe": "oracle_contact_pose_diffusion_v1", "clearance": args.clearance,
        "clearance_all_frames": args.clearance_all_frames,
        "split_clearance": args.split_clearance,
        "multi_clearance": args.multi_clearance,
        "train_episodes": len(train["token"]), "validation_episodes": len(validation["token"]),
        "sealed_test_used": False, "parameters": sum(p.numel() for p in model.parameters()),
        "curve": curve, "final": curve[-1], "elapsed_minutes": (time.time() - started) / 60,
        "args": vars(args),
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"model": model.state_dict(), "report": report,
                "token_mean": token_mean.cpu(), "token_scale": token_scale.cpu(),
                "condition_mean": condition_mean.cpu(), "condition_scale": condition_scale.cpu()},
               output.with_suffix(".pt"))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
