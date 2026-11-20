#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E7a: learn a compact, bank-free deformation trajectory representation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.training import seed_all

from .latent_model import DeformationAutoencoder
from .train_joint import deformation_metrics, prepare_joint
from .train_path import normalized_dino


@torch.no_grad()
def validate(model, data, state, deformation_scale, batch_size, device):
    model.eval()
    totals = {key: 0.0 for key in (
        "soft_deformation_rmse", "soft_amplitude_fraction",
        "soft_direction_cosine", "rigid_false_deformation",
    )}
    counts = {"soft": 0, "rigid": 0}
    latent_energy = 0.0
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device))
        clean_path = clean_path / state["token_scale"].to(device)
        target = batch["deformation"] / deformation_scale
        prediction, latent = model(
            target, clean_path, batch["point_reference"], batch["point_dino"],
            batch["point_valid"],
        )
        physical = prediction * deformation_scale
        mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        metrics = deformation_metrics(physical, batch["deformation"], mask, batch["is_soft"])
        for key, value in metrics.items():
            cohort = "soft" if key.startswith("soft") else "rigid"
            number = int(batch["is_soft"].sum()) if cohort == "soft" else int((~batch["is_soft"]).sum())
            if number:
                totals[key] += float(value) * number
        counts["soft"] += int(batch["is_soft"].sum())
        counts["rigid"] += int((~batch["is_soft"]).sum())
        latent_energy += float(latent.square().mean()) * len(latent)
    model.train()
    result = {
        key: value / max(counts["soft" if key.startswith("soft") else "rigid"], 1)
        for key, value in totals.items()
    }
    result["latent_rms"] = (latent_energy / max(sum(counts.values()), 1)) ** 0.5
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E7a_latent_autoencoder.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--minimum-steps", type=int, default=1500)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--latent-dim", type=int, default=24)
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, validation = prepare_joint(payload["train"]), prepare_joint(payload["validation"])
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    train = normalized_dino(train, path_state["dino_mean"], path_state["dino_scale"])
    validation = normalized_dino(validation, path_state["dino_mean"], path_state["dino_scale"])
    state = torch.load(args.c1, map_location="cpu", weights_only=False)
    soft_mask = train["is_soft"][:, None, None] & train["target_point_valid"]
    deformation_scale = torch.sqrt(
        (train["deformation"].square() * soft_mask[..., None]).sum()
        / (soft_mask.sum().clamp_min(1) * 3)
    ).clamp_min(0.005).reshape(1, 1, 1, 1)

    model = DeformationAutoencoder(latent_dim=args.latent_dim).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(42)
    soft_index = train["is_soft"].nonzero().flatten()
    rigid_index = (~train["is_soft"]).nonzero().flatten()
    half = args.batch // 2
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0
    started = time.time()
    for step in range(1, args.steps + 1):
        si = soft_index[torch.randint(len(soft_index), (half,), generator=generator)]
        ri = rigid_index[torch.randint(len(rigid_index), (args.batch - half,), generator=generator)]
        index = torch.cat((si, ri))[torch.randperm(args.batch, generator=generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device))
        clean_path = clean_path / state["token_scale"].to(device)
        target = batch["deformation"] / deformation_scale.to(device)
        prediction, latent = model(
            target, clean_path, batch["point_reference"], batch["point_dino"],
            batch["point_valid"],
        )
        weight = (batch["target_point_valid"] & batch["point_valid"][:, None])
        weight = weight[..., None].to(prediction.dtype)
        reconstruction = ((prediction - target).square() * weight).sum()
        reconstruction = reconstruction / (weight.sum().clamp_min(1) * 3)
        soft = batch["is_soft"]
        pv = prediction[soft] * weight[soft]
        tv = target[soft] * weight[soft]
        direction = (1 - torch.nn.functional.cosine_similarity(
            pv.flatten(1), tv.flatten(1), dim=-1, eps=1e-4,
        )).mean()
        predicted_amplitude = torch.sqrt(
            pv.square().sum((1, 2, 3)) / (weight[soft].sum((1, 2, 3)).clamp_min(1) * 3) + 1e-8
        )
        target_amplitude = torch.sqrt(
            tv.square().sum((1, 2, 3)) / (weight[soft].sum((1, 2, 3)).clamp_min(1) * 3) + 1e-8
        )
        amplitude = torch.nn.functional.smooth_l1_loss(
            predicted_amplitude, target_amplitude, beta=0.1,
        )
        latent_penalty = latent.square().mean()
        loss = reconstruction + 0.1 * direction + 0.1 * amplitude + 1e-4 * latent_penalty
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nonfinite = [
            name for name, parameter in model.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        ]
        if nonfinite:
            raise FloatingPointError(json.dumps({
                "step": step, "nonfinite_gradients": nonfinite[:12],
                "loss": float(loss.detach()),
            }))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step % args.check_every: continue
        metrics = validate(
            model, validation, state, deformation_scale.to(device), args.batch, device,
        )
        objective = (metrics["soft_deformation_rmse"]
                     + 0.1 * (1 - metrics["soft_direction_cosine"])
                     + 2 * metrics["rigid_false_deformation"])
        improved = objective < best - 1e-4
        if improved: best, stale = objective, 0
        else: stale += 1
        metrics.update(step=step, selection_objective=objective,
                       elapsed_minutes=(time.time() - started) / 60)
        curve.append(metrics); print(json.dumps(metrics), flush=True)
        checkpoint = {
            "model": model.state_dict(), "curve": curve, "args": vars(args),
            "deformation_scale": deformation_scale, "latent_dim": args.latent_dim,
            "dino_mean": path_state["dino_mean"], "dino_scale": path_state["dino_scale"],
            "architecture": "continuous_compact_deformation_autoencoder_v1",
            "material_labels_are_inputs": False, "deformation_bank": False,
            "sealed_test_used": False,
        }
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({
            "experiment": "E7a_latent_autoencoder", "curve": curve,
            "best_step": min(curve, key=lambda row: row["selection_objective"])["step"],
            "sealed_test_used": False,
        }, indent=2) + "\n")
        if step >= args.minimum_steps and stale >= args.patience: break


if __name__ == "__main__":
    main()
