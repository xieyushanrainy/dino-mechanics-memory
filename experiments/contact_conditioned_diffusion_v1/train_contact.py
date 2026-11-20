#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack

from .core import ContextDenoiser, boundary_tokens, contact_labels, sample_context_ddim


def add_labels(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    data["contact_label"] = contact_labels(data)
    data["contact_token"] = torch.nn.functional.one_hot(
        data["contact_label"], 7
    ).to(torch.float32) * 2 - 1
    data["boundary_token"], data["boundary_mask"] = boundary_tokens(data)
    return data


def binary_f1(predicted: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    p, t = (predicted > 0) & valid, (truth > 0) & valid
    tp = (p & t).sum(-1).float()
    fp = (p & ~t & valid).sum(-1).float()
    fn = (~p & t & valid).sum(-1).float()
    return 2 * tp / (2 * tp + fp + fn).clamp_min(1)


def first_contact_error(predicted: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    frames = predicted.shape[-1]
    index = torch.arange(frames, device=predicted.device)
    sentinel = torch.full_like(index, frames)
    p = torch.where((predicted > 0) & valid, index, sentinel).amin(-1)
    t = torch.where((truth > 0) & valid, index, sentinel).amin(-1)
    return (p - t).abs().float()


@torch.no_grad()
def evaluate(model, data, condition_mean, condition_scale, args, device):
    model.eval()
    totals = {"committed_contact_f1": 0.0, "best_contact_f1": 0.0,
              "committed_first_contact_mae": 0.0, "best_first_contact_mae": 0.0,
              "committed_plane_accuracy": 0.0, "best_plane_accuracy": 0.0,
              "unique_plans": 0.0}
    count = 0
    generator = torch.Generator(device=device).manual_seed(1042)
    for start in range(0, len(data["condition"]), args.eval_batch):
        end = min(start + args.eval_batch, len(data["condition"]))
        batch = {key: value[start:end].to(device) for key, value in data.items()}
        size = end - start
        condition = (batch["condition"] - condition_mean) / condition_scale
        repeated = condition[:, None].expand(-1, args.samples, -1).reshape(
            size * args.samples, -1
        )
        planes = batch["boundary_token"][:, None].expand(
            -1, args.samples, -1, -1
        ).reshape(size * args.samples, 6, 7)
        plane_mask = batch["boundary_mask"][:, None].expand(
            -1, args.samples, -1
        ).reshape(size * args.samples, 6)
        sampled = sample_context_ddim(
            model, repeated, (size * args.samples, args.frames, 7),
            args.diffusion_steps, generator,
            planes if args.boundary_attention else None,
            plane_mask if args.boundary_attention else None,
        )
        predicted = sampled.reshape(size, args.samples, args.frames, 7).argmax(-1)
        truth = batch["contact_label"][:, None].expand(-1, args.samples, -1)
        valid = batch["valid"][:, None].expand_as(truth)
        f1 = binary_f1(predicted, truth, valid)
        timing = first_contact_error(predicted, truth, valid)
        identity_mask = (truth > 0) & valid
        plane = ((predicted == truth) & identity_mask).sum(-1) / identity_mask.sum(-1).clamp_min(1)
        choice = f1.argmax(1)
        totals["committed_contact_f1"] += float(f1[:, 0].sum())
        totals["best_contact_f1"] += float(f1.max(1).values.sum())
        totals["committed_first_contact_mae"] += float(timing[:, 0].sum())
        totals["best_first_contact_mae"] += float(timing.gather(1, choice[:, None]).sum())
        totals["committed_plane_accuracy"] += float(plane[:, 0].sum())
        totals["best_plane_accuracy"] += float(plane.gather(1, choice[:, None]).sum())
        for episode in predicted:
            totals["unique_plans"] += len({tuple(row.tolist()) for row in episode})
        count += size
    model.train()
    return {key: value / max(count, 1) for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--check-every", type=int, default=2500)
    parser.add_argument("--boundary-attention", action="store_true")
    args = parser.parse_args()

    seed_all(42)
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = add_labels(stack(payload["train"], True))
    validation = add_labels(stack(payload["validation"], True))
    args.frames = train["contact_token"].shape[1]
    condition_mean = train["condition"].mean(0, keepdim=True).to(device)
    condition_scale = train["condition"].std(0, keepdim=True).clamp_min(1e-3).to(device)
    model = ContextDenoiser(
        7, train["condition"].shape[-1], args.frames, args.width, args.blocks,
        use_boundary_attention=args.boundary_attention,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    _, abar = cosine_schedule(args.diffusion_steps, device)
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started, running, curve = time.time(), 0.0, []
    for step in range(args.steps):
        index = torch.randint(len(train["condition"]), (args.batch,), generator=index_generator)
        clean = train["contact_token"][index].to(device)
        condition = (train["condition"][index].to(device) - condition_mean) / condition_scale
        t = torch.randint(args.diffusion_steps, (args.batch,), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[t][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        planes = train["boundary_token"][index].to(device) if args.boundary_attention else None
        plane_mask = train["boundary_mask"][index].to(device) if args.boundary_attention else None
        prediction = model(noisy, t, condition, planes, plane_mask)
        loss = (prediction - noise).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += float(loss.detach())
        if (step + 1) % args.check_every == 0 or step + 1 == args.steps:
            metrics = evaluate(model, validation, condition_mean, condition_scale, args, device)
            metrics.update(step=step + 1, loss=running / min(args.check_every, step + 1),
                           elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics)
            print(json.dumps(metrics), flush=True)
            running = 0.0
    report = {
        "probe": "contact_plan_diffusion_v1", "boundary_attention": args.boundary_attention,
        "train_episodes": len(train["condition"]),
        "validation_episodes": len(validation["condition"]), "sealed_test_used": False,
        "parameters": sum(p.numel() for p in model.parameters()), "curve": curve,
        "final": curve[-1], "elapsed_minutes": (time.time() - started) / 60,
        "args": vars(args),
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"model": model.state_dict(), "report": report,
                "condition_mean": condition_mean.cpu(),
                "condition_scale": condition_scale.cpu()}, output.with_suffix(".pt"))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
