#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from .core import make_targets, sample_x0


@torch.no_grad()
def evaluate(model, data, mean, scale, condition_mean, condition_scale, abar, device):
    model.eval(); total = 0.0; count = 0
    generator = torch.Generator(device=device).manual_seed(1042)
    for start in range(0, len(data["token"]), 32):
        batch = {key: value[start:start + 32].to(device) for key, value in data.items()}
        condition = (batch["condition"] - condition_mean) / condition_scale
        clean = sample_x0(model, abar, condition, (len(batch["token"]), batch["token"].shape[1], 2), generator)
        delta = clean * scale + mean
        xy = batch["observed_com"][:, None, :2] + torch.cumsum(delta * batch["radius"][:, None, None], 1)
        error = torch.linalg.vector_norm(xy - batch["com"][..., :2], dim=-1) / batch["radius"][:, None]
        valid = batch["valid"]
        total += float(torch.sqrt((error.square() * valid).sum(-1) / valid.sum(-1).clamp_min(1)).sum())
        count += len(batch["token"])
    model.train(); return total / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--base", default="runs/diffusion_rigid_trace_v1/kubric_se3_full_rngfixed.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=1000)
    parser.add_argument("--trajectory-weight", type=float, default=0.5)
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = make_targets(stack(payload["train"], True)); validation = make_targets(stack(payload["validation"], True))
    target = train["token"][..., 3:5]
    mean = target.mean((0, 1), keepdim=True).to(device)
    scale = target.std((0, 1), keepdim=True).clamp_min(1e-3).to(device)
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    condition_mean = base["condition_mean"].to(device); condition_scale = base["condition_scale"].to(device)
    frames = target.shape[1]; model = TemporalDenoiser(2, train["condition"].shape[-1], frames, width=128, blocks=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    _, abar = cosine_schedule(30, device); generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42); output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, running, started = [], {"loss": 0.0, "x0": 0.0, "trajectory": 0.0}, time.time()
    for step_index in range(1, args.steps + 1):
        index = torch.randint(len(train["token"]), (args.batch,), generator=index_generator)
        clean = (train["token"][index, :, 3:5].to(device) - mean) / scale
        condition = (train["condition"][index].to(device) - condition_mean) / condition_scale
        step = torch.randint(30, (args.batch,), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator); a = abar[step][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(noisy, step, condition).clamp(-6, 6); x0_loss = (prediction - clean).square().mean()
        delta = prediction * scale + mean
        radius = train["radius"][index].to(device)
        xy = train["observed_com"][index, None, :2].to(device) + torch.cumsum(delta * radius[:, None, None], 1)
        valid = train["valid"][index].to(device); truth = train["com"][index, :, :2].to(device)
        trajectory = (((xy - truth) / radius[:, None, None]).square().sum(-1) * valid).sum() / valid.sum().clamp_min(1)
        loss = x0_loss + args.trajectory_weight * trajectory
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        for key, value in {"loss": loss, "x0": x0_loss, "trajectory": trajectory}.items(): running[key] += float(value.detach())
        if step_index % args.check_every == 0:
            rmse = evaluate(model, validation, mean, scale, condition_mean, condition_scale, abar, device)
            metrics = {"tangent_com_rmse": rmse, **{f"train_{key}": value / args.check_every for key, value in running.items()},
                       "step": step_index, "elapsed_minutes": (time.time() - started) / 60}
            curve.append(metrics); print(json.dumps(metrics), flush=True)
            checkpoint = {"model": model.state_dict(), "curve": curve, "args": vars(args), "mean": mean.cpu(), "scale": scale.cpu()}
            torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
            output.write_text(json.dumps({"probe": "tangent_adapter_v1", "curve": curve, "final": metrics,
                              "sealed_test_used": False}, indent=2) + "\n"); running = {key: 0.0 for key in running}
    print(f"wrote {output}")


if __name__ == "__main__": main()
