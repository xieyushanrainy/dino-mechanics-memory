#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all
from experiments.kubric_multiobject_v1.history_model import build_history_model
from experiments.kubric_multiobject_v1.k5_budget_and_dino import collate, exact_rotation, model_feed
from experiments.kubric_multiobject_v1.kubric_data import KubricObjects, quaternion_to_matrix

from .core import TemporalDenoiser, cosine_schedule, decode_increments, encode_increments, sample_ddpm

DEG = 180.0 / math.pi


@torch.no_grad()
def prepare_split(pool, trunk, device, label):
    rows = []
    for position in range(len(pool)):
        sample = pool[position]
        batch = collate(sample, device)
        output = trunk(**model_feed(batch, 0))
        mask = batch["input_mask"][:, None, :, None].to(output.physical_hidden.dtype)
        condition = (output.physical_hidden * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
        _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
        rotation = exact_rotation(batch)
        com = batch["target"].mean(2)
        # exact_rotation() and the trunk both report orientation relative to the
        # final observed frame, so the trajectory anchor in this coordinate
        # system is identity (not the simulator's absolute quaternion).
        observed_r = torch.eye(3, device=device)[None]
        observed_c = sample["x1"][sample["input_mask"]].mean(0, keepdim=True).to(device)
        valid = batch["target_mask"].any(2)
        rows.append({
            "condition": condition[0].cpu(), "rotation": rotation[0].cpu(),
            "com": com[0].cpu(), "observed_rotation": observed_r[0].cpu(),
            "observed_com": observed_c[0].cpu(), "radius": radius[0].cpu(),
            "prior_rotation": output.rotation[0].cpu(), "prior_com": output.com[0].cpu(),
            "valid": valid[0].cpu(), "asset": sample["asset"], "scene": sample["scene"],
        })
        if (position + 1) % 100 == 0:
            print(f"    {label} {position + 1}/{len(pool)}", flush=True)
    return rows


def build_cache(args, device):
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    train_pool = KubricObjects(args.root, "train", observed_frames=2,
                               predict_from=args.predict_from, limit=args.episodes)
    validation_pool = KubricObjects(args.root, "validation", observed_frames=2,
                                    predict_from=args.predict_from,
                                    limit=args.validation_episodes)
    if train_pool.assets & validation_pool.assets:
        raise RuntimeError("asset leakage between train and validation")
    trunk = build_history_model(config, device, 0, 0, frames=args.frames)
    state = torch.load(args.trunk, map_location=device, weights_only=False)
    trunk.load_state_dict(state["model"], strict=True)
    trunk.gradient_checkpointing = False
    trunk.eval()
    for parameter in trunk.parameters():
        parameter.requires_grad_(False)
    train = prepare_split(train_pool, trunk, device, "train")
    validation = prepare_split(validation_pool, trunk, device, "validation")
    payload = {
        "train": train, "validation": validation, "predict_from": args.predict_from,
        "frames": args.frames, "train_assets": len(train_pool.assets),
        "validation_assets": len(validation_pool.assets), "sealed_test_used": False,
    }
    Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.cache)
    print(f"  wrote {args.cache}: {len(train)} train / {len(validation)} validation")
    return payload


def stack(rows, se3):
    def s(key): return torch.stack([row[key] for row in rows])
    target_token = encode_increments(s("observed_rotation"), s("rotation"),
                                     s("observed_com"), s("com"), s("radius"), se3)
    prior_token = encode_increments(s("observed_rotation"), s("prior_rotation"),
                                    s("observed_com"), s("prior_com"), s("radius"), se3)
    return {
        "token": target_token - prior_token, "prior_token": prior_token,
        "condition": s("condition"), "rotation": s("rotation"),
        "com": s("com"), "observed_rotation": s("observed_rotation"),
        "observed_com": s("observed_com"), "radius": s("radius"), "valid": s("valid"),
    }


@torch.no_grad()
def evaluate(model, data, mean, scale, condition_mean, condition_scale,
             args, device, generator):
    model.eval()
    totals = {"best_rotation": 0.0, "committed_rotation": 0.0,
              "com_rmse": 0.0, "spread": 0.0, "spike": 0.0}
    count = 0
    for start in range(0, len(data["token"]), args.eval_batch):
        end = min(start + args.eval_batch, len(data["token"]))
        batch = {k: v[start:end].to(device) for k, v in data.items()}
        size = end - start
        condition = ((batch["condition"] - condition_mean) / condition_scale)
        repeated = condition[:, None].expand(size, args.samples, -1).reshape(size * args.samples, -1)
        normalized = sample_ddpm(
            model, repeated, (size * args.samples, args.frames, model.channels),
            args.diffusion_steps, generator,
        )
        token = normalized * scale + mean + batch["prior_token"][:, None].expand(
            size, args.samples, args.frames, model.channels
        ).reshape(size * args.samples, args.frames, model.channels)
        com, rotation = decode_increments(
            token,
            batch["observed_rotation"][:, None].expand(size, args.samples, 3, 3).reshape(-1, 3, 3),
            batch["observed_com"][:, None].expand(size, args.samples, 3).reshape(-1, 3),
            batch["radius"][:, None].expand(size, args.samples).reshape(-1),
            args.arm == "se3",
        )
        rotation = rotation.reshape(size, args.samples, args.frames, 3, 3)
        com = com.reshape(size, args.samples, args.frames, 3)
        truth_r = batch["rotation"][:, None]
        valid = batch["valid"][:, None]
        error = rotation_geodesic(rotation, truth_r) * DEG
        per_sample = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        totals["best_rotation"] += float(per_sample.min(1).values.sum())
        totals["committed_rotation"] += float(per_sample[:, 0].sum())
        pair = rotation_geodesic(rotation[:, :, None], rotation[:, None, :]) * DEG
        off = ~torch.eye(args.samples, dtype=torch.bool, device=device)
        totals["spread"] += float(pair[:, :, :, -1][:, off].mean(-1).sum())
        if args.arm == "se3":
            # Committed sample, matching committed_rotation. Averaging all S
            # samples here without also multiplying the denominator by S inflated
            # the original smoke metric by sqrt(S).
            com_error = torch.linalg.vector_norm(com[:, 0] - batch["com"], dim=-1)
            totals["com_rmse"] += float(
                torch.sqrt((com_error.square() * batch["valid"]).sum(1)
                           / batch["valid"].sum(1).clamp_min(1)).sum()
            )
        predicted_step = rotation_geodesic(rotation[:, 0, 1:], rotation[:, 0, :-1]) * DEG
        truth_step = rotation_geodesic(batch["rotation"][:, 1:], batch["rotation"][:, :-1]) * DEG
        ratio = predicted_step.max(-1).values / truth_step.max(-1).values.clamp_min(1e-3)
        totals["spike"] += float((ratio > 3).sum())
        count += size
    model.train()
    return {k: value / max(count, 1) for k, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--dataset-label", default="kubric")
    parser.add_argument("--config", default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--trunk", default="runs/kubric_mixture_v1/checkpoints/K1.pt")
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/kubric_cache.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", choices=("rotation", "se3"), required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--validation-episodes", type=int, default=0)
    parser.add_argument("--predict-from", type=int, default=8)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--check-every", type=int, default=5000)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    seed_all(42)
    device = torch.device(args.device)
    if args.rebuild_cache or not Path(args.cache).exists():
        payload = build_cache(args, device)
    else:
        payload = torch.load(args.cache, map_location="cpu", weights_only=False)
        print(f"  reusing {args.cache}: {len(payload['train'])} train / "
              f"{len(payload['validation'])} validation")
    train, validation = stack(payload["train"], args.arm == "se3"), stack(
        payload["validation"], args.arm == "se3"
    )
    token_mean = train["token"].mean((0, 1), keepdim=True).to(device)
    token_scale = train["token"].std((0, 1), keepdim=True).clamp_min(1e-3).to(device)
    condition_mean = train["condition"].mean(0, keepdim=True).to(device)
    condition_scale = train["condition"].std(0, keepdim=True).clamp_min(1e-3).to(device)
    model = TemporalDenoiser(train["token"].shape[-1], train["condition"].shape[-1],
                             args.frames, args.width, args.blocks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    beta, abar = cosine_schedule(args.diffusion_steps, device)
    generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    curve, running, started = [], 0.0, time.time()
    model.train()
    for step in range(args.steps):
        index = torch.randint(len(train["token"]), (args.batch,), generator=index_generator)
        clean = train["token"][index].to(device)
        clean = (clean - token_mean) / token_scale
        condition = train["condition"][index].to(device)
        condition = (condition - condition_mean) / condition_scale
        t = torch.randint(args.diffusion_steps, (args.batch,), device=device, generator=generator)
        noise = torch.randn(clean.shape, device=device, generator=generator)
        a = abar[t][:, None, None]
        noisy = torch.sqrt(a) * clean + torch.sqrt(1 - a) * noise
        prediction = model(noisy, t, condition)
        loss = (prediction - noise).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += float(loss.detach())
        if (step + 1) % args.check_every == 0 or step + 1 == args.steps:
            # Evaluation must not advance the training RNG: doing so makes the
            # subsequent optimisation path depend on check_every. Resetting this
            # stream also makes checkpoint-to-checkpoint changes attributable to
            # the model rather than to a new set of sampled futures.
            eval_generator = torch.Generator(device=device).manual_seed(1042)
            metrics = evaluate(model, validation, token_mean, token_scale,
                               condition_mean, condition_scale, args, device,
                               eval_generator)
            metrics.update(step=step + 1, loss=running / min(args.check_every, step + 1),
                           elapsed_minutes=(time.time() - started) / 60)
            curve.append(metrics)
            print(json.dumps(metrics), flush=True)
            running = 0.0
    report = {
        "probe": "conditional_ddpm_incremental_rigid_trace_v1", "dataset": args.dataset_label,
        "arm": args.arm, "train_episodes": len(train["token"]),
        "validation_episodes": len(validation["token"]), "train_assets": payload["train_assets"],
        "validation_assets": payload["validation_assets"], "sealed_test_used": False,
        "parameters": sum(p.numel() for p in model.parameters()), "curve": curve,
        "final": curve[-1], "diffusion_steps": args.diffusion_steps,
        "samples": args.samples, "elapsed_minutes": (time.time() - started) / 60,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"model": model.state_dict(), "report": report,
                "token_mean": token_mean.cpu(), "token_scale": token_scale.cpu(),
                "condition_mean": condition_mean.cpu(), "condition_scale": condition_scale.cpu()},
               output.with_suffix(".pt"))
    print(f"  wrote {output}")


if __name__ == "__main__":
    main()
