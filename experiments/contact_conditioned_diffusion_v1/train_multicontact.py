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

from .core import ContextDenoiser, sample_context_ddim
from .train_pose import prepare_multi


def f1_score(predicted, truth, valid):
    valid = valid[..., None]
    tp = (predicted & truth & valid).sum((-1, -2)).float()
    fp = (predicted & ~truth & valid).sum((-1, -2)).float()
    fn = (~predicted & truth & valid).sum((-1, -2)).float()
    return 2 * tp / (2 * tp + fp + fn).clamp_min(1)


@torch.no_grad()
def evaluate(model, data, cm, cs, args, device):
    model.eval(); generator = torch.Generator(device=device).manual_seed(1042)
    committed = best = corner_committed = corner_best = 0.0; count = 0
    for start in range(0, len(data["condition"]), args.eval_batch):
        end = min(start + args.eval_batch, len(data["condition"])); size = end - start
        condition = (data["condition"][start:end].to(device) - cm) / cs
        condition = condition[:, None].expand(-1, args.samples, -1).reshape(size * args.samples, -1)
        planes = data["boundary_token"][start:end].to(device)[:, None].expand(
            -1, args.samples, -1, -1).reshape(size * args.samples, 6, 7)
        masks = data["boundary_mask"][start:end].to(device)[:, None].expand(
            -1, args.samples, -1).reshape(size * args.samples, 6)
        sampled = sample_context_ddim(model, condition, (size * args.samples, args.frames, 6),
                                      args.diffusion_steps, generator, planes, masks)
        predicted = sampled.reshape(size, args.samples, args.frames, 6) > 0
        truth = (data["multi_contact_token"][start:end].to(device) > 0)[:, None].expand_as(predicted)
        valid = data["valid"][start:end].to(device)[:, None].expand(size, args.samples, -1)
        f1 = f1_score(predicted, truth, valid)
        corner = truth.sum(-1) > 1
        corner_recall = (predicted & truth & corner[..., None]).sum((-1, -2)).float()
        corner_recall /= (truth & corner[..., None]).sum((-1, -2)).clamp_min(1)
        committed += float(f1[:, 0].sum()); best += float(f1.max(1).values.sum())
        corner_committed += float(corner_recall[:, 0].sum())
        corner_best += float(corner_recall.max(1).values.sum()); count += size
    model.train()
    return {"committed_multilabel_f1": committed / count, "best_multilabel_f1": best / count,
            "committed_corner_recall": corner_committed / count,
            "best_corner_recall": corner_best / count}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    p.add_argument("--output", required=True); p.add_argument("--device", default="mps")
    p.add_argument("--steps", type=int, default=5000); p.add_argument("--batch", type=int, default=64)
    p.add_argument("--eval-batch", type=int, default=32); p.add_argument("--samples", type=int, default=8)
    p.add_argument("--diffusion-steps", type=int, default=30); p.add_argument("--width", type=int, default=128)
    p.add_argument("--blocks", type=int, default=4); p.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args(); seed_all(42); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = prepare_multi(stack(payload["train"], True)); val = prepare_multi(stack(payload["validation"], True))
    args.frames = train["multi_contact_token"].shape[1]
    cm = train["condition"].mean(0, keepdim=True).to(device)
    cs = train["condition"].std(0, keepdim=True).clamp_min(1e-3).to(device)
    model = ContextDenoiser(6, train["condition"].shape[-1], args.frames, args.width, args.blocks,
                            use_boundary_attention=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    _, abar = cosine_schedule(args.diffusion_steps, device)
    generator = torch.Generator(device=device).manual_seed(42); indices = torch.Generator().manual_seed(42)
    started = time.time(); running = 0.0
    for step in range(args.steps):
        index = torch.randint(len(train["condition"]), (args.batch,), generator=indices)
        clean = train["multi_contact_token"][index].to(device)
        condition = (train["condition"][index].to(device) - cm) / cs
        t = torch.randint(args.diffusion_steps, (args.batch,), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator); a = abar[t][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(noisy, t, condition, train["boundary_token"][index].to(device),
                           train["boundary_mask"][index].to(device))
        loss = (prediction - noise).square().mean(); optimizer.zero_grad(set_to_none=True)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        running += float(loss.detach())
    metrics = evaluate(model, val, cm, cs, args, device)
    metrics.update(loss=running / args.steps, elapsed_minutes=(time.time() - started) / 60)
    report = {"probe": "multilabel_contact_diffusion_v1", "final": metrics,
              "sealed_test_used": False, "args": vars(args)}
    output = Path(args.output); output.write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"model": model.state_dict(), "report": report,
                "condition_mean": cm.cpu(), "condition_scale": cs.cpu()}, output.with_suffix(".pt"))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__": main()
