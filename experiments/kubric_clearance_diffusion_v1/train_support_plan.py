#!/usr/bin/env python3
"""Diffuse support-face direction, settles-within-horizon, and rest onset."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack

from .core import make_targets, sample_x0
from .train import repeat
from .train_support_conditioned import add_support_labels


CHANNELS = 5


@torch.no_grad()
def evaluate(model, data, state, abar, args, device):
    model.eval(); size = len(data["condition"])
    source = {key: value.to(device) for key, value in data.items()}
    batch = repeat(source, args.samples)
    condition = ((batch["condition"] - state["condition_mean"].to(device))
                 / state["condition_scale"].to(device))
    generator = torch.Generator(device=device).manual_seed(1042)
    clean = sample_x0(model, abar, condition, (size * args.samples, 1, CHANNELS), generator)
    plan = clean[:, 0].reshape(size, args.samples, CHANNELS)
    truth = data["support_episode"][:, None]
    target_up = data["support_condition"][:, None, :3]
    predicted_up = torch.nn.functional.normalize(plan[..., :3], dim=-1)
    cosine = (predicted_up.cpu() * target_up).sum(-1).clamp(-1, 1)
    tilt = torch.acos(cosine) * 180 / np.pi
    result = {"mean_positive_face_tilt": float(tilt[truth.expand_as(tilt)].mean())}
    for threshold in (0.25, 0.5, 0.75, 0.9):
        predicted = plan[..., 3].cpu() >= threshold
        committed = predicted[:, 0]
        tp = committed & truth[:, 0]; fp = committed & ~truth[:, 0]
        precision = tp.sum() / committed.sum().clamp_min(1)
        recall = tp.sum() / truth[:, 0].sum().clamp_min(1)
        best_recall = (predicted & truth).any(1).sum() / truth[:, 0].sum().clamp_min(1)
        false_positive = fp.sum() / (~truth[:, 0]).sum().clamp_min(1)
        onset_error = (plan[:, 0, 4].cpu() - data["support_condition"][:, 4]).abs()
        result[f"threshold_{threshold}"] = {
            "precision": float(precision), "recall": float(recall),
            "best_of_n_recall": float(best_recall), "false_positive_rate": float(false_positive),
            "onset_mae_positive": float(onset_error[data["support_episode"]].mean()),
            "face_tilt_positive_committed": float(tilt[:, 0][data["support_episode"]].mean()),
        }
    model.train(); return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--reference", default="runs/kubric_clearance_diffusion_v1/K2_clearance_3000_step2500.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--rest-fraction", type=float, default=0.5)
    parser.add_argument("--flag-weight", type=float, default=2.0)
    parser.add_argument("--onset-weight", type=float, default=1.0)
    parser.add_argument("--face-weight", type=float, default=1.0)
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = add_support_labels(make_targets(stack(payload["train"], True)))
    validation = add_support_labels(make_targets(stack(payload["validation"], True)))
    state = torch.load(args.reference, map_location=device, weights_only=False)
    condition_dim = train["condition"].shape[-1]
    model = TemporalDenoiser(CHANNELS, condition_dim, 1, width=128, blocks=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    rest_index = train["support_episode"].nonzero().flatten()
    moving_index = (~train["support_episode"]).nonzero().flatten()
    rest_count = int(round(args.batch * args.rest_fraction)); moving_count = args.batch - rest_count
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve = []; started = time.time(); running = 0.0
    for step_index in range(1, args.steps + 1):
        ri = rest_index[torch.randint(len(rest_index), (rest_count,), generator=index_generator)]
        mi = moving_index[torch.randint(len(moving_index), (moving_count,), generator=index_generator)]
        index = torch.cat((ri, mi))[torch.randperm(args.batch, generator=index_generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        target = batch["support_condition"][:, None]
        condition = ((batch["condition"] - state["condition_mean"].to(device))
                     / state["condition_scale"].to(device))
        step = torch.randint(30, (args.batch,), device=device, generator=generator)
        noise = torch.randn(target.shape, device=device, generator=generator)
        a = abar[step][:, None, None]; noisy = torch.sqrt(a) * target + torch.sqrt(1 - a) * noise
        prediction = model(noisy, step, condition).clamp(-2, 2)
        rest = batch["support_episode"].to(prediction.dtype)
        base = (prediction[..., 3] - target[..., 3]).square().mean()
        flag = (prediction[:, 0, 3] - target[:, 0, 3]).square().mean()
        onset = (((prediction[:, 0, 4] - target[:, 0, 4]).square()) * rest).sum() / rest.sum().clamp_min(1)
        predicted_up = torch.nn.functional.normalize(prediction[:, 0, :3], dim=-1)
        face = ((1 - (predicted_up * target[:, 0, :3]).sum(-1).clamp(-1, 1)) * rest).sum()
        face = face / rest.sum().clamp_min(1)
        loss = base + args.flag_weight * flag + args.onset_weight * onset + args.face_weight * face
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); running += float(loss.detach())
        if step_index % args.check_every == 0:
            metrics = evaluate(model, validation, state, abar, args, device)
            row = {"step": step_index, "train_loss": running / args.check_every,
                   "elapsed_minutes": (time.time() - started) / 60, **metrics}
            curve.append(row); print(json.dumps(row), flush=True)
            checkpoint = {"model": model.state_dict(), "curve": curve, "args": vars(args),
                          "condition_mean": state["condition_mean"].cpu(),
                          "condition_scale": state["condition_scale"].cpu()}
            torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
            output.write_text(json.dumps({"probe": "support_plan_diffusion_v1", "curve": curve,
                              "final": curve[-1], "sealed_test_used": False}, indent=2) + "\n")
            running = 0.0
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
