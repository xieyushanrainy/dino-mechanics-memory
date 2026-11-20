#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E7b: diffuse a compact coherent deformation latent with protected E1b path."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like

from .latent_model import DeformationAutoencoder, JointPathLatentDiffusion
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_joint import deformation_metrics, prepare_joint
from .train_path import condition, normalized_dino


@torch.no_grad()
def encode_all(autoencoder, data, state, scale, batch_size, device):
    encoded = []
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        path = (batch["token"] - state["token_mean"].to(device))
        path = path / state["token_scale"].to(device)
        latent = autoencoder.encode(
            batch["deformation"] / scale, batch["point_reference"],
            batch["point_dino"], batch["point_valid"],
        )
        encoded.append(latent.cpu())
    return torch.cat(encoded)


@torch.no_grad()
def validate(model, autoencoder, data, encoded, state, abar, latent_mean,
             latent_scale, deformation_scale, batch_size, device, fixed_step,
             prediction_type="x0"):
    model.eval()
    totals = {key: 0.0 for key in (
        "soft_latent_x0", "rigid_latent_x0", "soft_deformation_rmse",
        "soft_amplitude_fraction", "soft_direction_cosine", "rigid_false_deformation",
    )}
    counts = {"soft": 0, "rigid": 0}
    generator = torch.Generator(device=device).manual_seed(271828)
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        size = len(batch["token"]); soft = batch["is_soft"]
        clean_path = (batch["token"] - state["token_mean"].to(device))
        clean_path = clean_path / state["token_scale"].to(device)
        clean_latent = (encoded[start:start + size].to(device) - latent_mean) / latent_scale
        step = torch.full((size,), fixed_step, device=device, dtype=torch.long)
        a = abar[step][:, None, None]
        noisy_path = torch.sqrt(a) * clean_path + torch.sqrt(1 - a) * torch.randn(
            clean_path.shape, device=device, generator=generator,
        )
        latent_noise = torch.randn(clean_latent.shape, device=device, generator=generator)
        noisy_latent = torch.sqrt(a) * clean_latent + torch.sqrt(1 - a) * latent_noise
        plan = null_plan_like(batch["support_condition"])
        cond = condition(batch, state, device, plan)
        predicted_path, latent_output = model(
            noisy_path, noisy_latent, step, cond, batch["plane_features"],
            batch["physics_boundary_mask"], batch["dino_global"],
        )
        predicted_latent = (
            torch.sqrt(a) * noisy_latent - torch.sqrt(1 - a) * latent_output
            if prediction_type == "v" else latent_output
        )
        latent_error = (predicted_latent - clean_latent).square().mean((1, 2))
        decoded_latent = predicted_latent * latent_scale + latent_mean
        deformation = autoencoder.decode(
            decoded_latent, predicted_path, batch["point_reference"],
            batch["point_dino"], batch["point_valid"],
        ) * deformation_scale
        mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        metrics = deformation_metrics(deformation, batch["deformation"], mask, soft)
        for name, selector in (("soft", soft), ("rigid", ~soft)):
            number = int(selector.sum()); counts[name] += number
            if number:
                totals[f"{name}_latent_x0"] += float(latent_error[selector].sum())
        for key, value in metrics.items():
            cohort = "soft" if key.startswith("soft") else "rigid"
            number = int(soft.sum()) if cohort == "soft" else int((~soft).sum())
            if number:
                totals[key] += float(value) * number
    model.train()
    return {
        key: value / max(counts["soft" if key.startswith("soft") else "rigid"], 1)
        for key, value in totals.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E7a_latent_autoencoder_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E7b_latent_diffusion.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--minimum-steps", type=int, default=1500)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--high-noise-fraction", type=float, default=0.6)
    parser.add_argument("--prediction-type", choices=("x0", "v"), default="x0")
    parser.add_argument("--latent-normalization", choices=("global", "per_frame"),
                        default="global")
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, validation = prepare_joint(payload["train"]), prepare_joint(payload["validation"])
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    train = normalized_dino(train, path_state["dino_mean"], path_state["dino_scale"])
    validation = normalized_dino(validation, path_state["dino_mean"], path_state["dino_scale"])
    state = torch.load(args.c1, map_location=device, weights_only=False)
    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    autoencoder = DeformationAutoencoder(ae_state["latent_dim"]).to(device)
    autoencoder.load_state_dict(ae_state["model"]); autoencoder.eval()
    for parameter in autoencoder.parameters(): parameter.requires_grad_(False)
    deformation_scale = ae_state["deformation_scale"].to(device)
    encoded_train = encode_all(autoencoder, train, state, deformation_scale, args.batch, device)
    encoded_validation = encode_all(autoencoder, validation, state, deformation_scale, args.batch, device)
    if args.latent_normalization == "per_frame":
        latent_mean = encoded_train.mean(0, keepdim=True).to(device)
        latent_scale = encoded_train.std(0, keepdim=True).clamp_min(0.05).to(device)
    else:
        latent_mean = encoded_train.mean((0, 1), keepdim=True).to(device)
        latent_scale = encoded_train.std((0, 1), keepdim=True).clamp_min(0.05).to(device)

    frames = train["token"].shape[1]; condition_dim = train["condition"].shape[-1] + 5
    base = load_c1(state, condition_dim, frames, device)
    path = ProtectedDinoPathDenoiser(
        base, 6, condition_dim, train["dino_global"].shape[-1], frames,
    ).to(device)
    path.load_state_dict(path_state["model"]); path.eval()
    model = JointPathLatentDiffusion(
        path, ae_state["latent_dim"], condition_dim, frames,
    ).to(device).train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )
    _, abar = cosine_schedule(30, device)
    noise_generator = torch.Generator(device=device).manual_seed(42)
    index_generator = torch.Generator().manual_seed(42)
    soft_index = train["is_soft"].nonzero().flatten(); rigid_index = (~train["is_soft"]).nonzero().flatten()
    half = args.batch // 2
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0
    started = time.time()
    for step_index in range(1, args.steps + 1):
        si = soft_index[torch.randint(len(soft_index), (half,), generator=index_generator)]
        ri = rigid_index[torch.randint(len(rigid_index), (args.batch - half,), generator=index_generator)]
        index = torch.cat((si, ri))[torch.randperm(args.batch, generator=index_generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device))
        clean_path = clean_path / state["token_scale"].to(device)
        clean_latent = (encoded_train[index].to(device) - latent_mean) / latent_scale
        diffusion_step = torch.randint(30, (args.batch,), device=device, generator=noise_generator)
        high = torch.rand(args.batch, device=device, generator=noise_generator) < args.high_noise_fraction
        high_step = torch.randint(20, 30, (args.batch,), device=device, generator=noise_generator)
        diffusion_step = torch.where(high, high_step, diffusion_step)
        a = abar[diffusion_step][:, None, None]
        noisy_path = torch.sqrt(a) * clean_path + torch.sqrt(1 - a) * torch.randn(
            clean_path.shape, device=device, generator=noise_generator,
        )
        latent_noise = torch.randn(clean_latent.shape, device=device, generator=noise_generator)
        noisy_latent = torch.sqrt(a) * clean_latent + torch.sqrt(1 - a) * latent_noise
        dropped = (torch.rand(args.batch, generator=index_generator) < 0.5).to(device)
        plan = batch["support_condition"].clone(); plan[dropped] = null_plan_like(plan[dropped])
        cond = condition(batch, state, device, plan)
        predicted_path, latent_output = model(
            noisy_path, noisy_latent, diffusion_step, cond, batch["plane_features"],
            batch["physics_boundary_mask"], batch["dino_global"],
        )
        if args.prediction_type == "v":
            latent_target = torch.sqrt(a) * latent_noise - torch.sqrt(1 - a) * clean_latent
            latent_loss = (latent_output - latent_target).square().mean()
            predicted_latent = torch.sqrt(a) * noisy_latent - torch.sqrt(1 - a) * latent_output
        else:
            predicted_latent = latent_output
            latent_loss = (predicted_latent - clean_latent).square().mean()
        decoded = autoencoder.decode(
            predicted_latent * latent_scale + latent_mean, predicted_path,
            batch["point_reference"], batch["point_dino"], batch["point_valid"],
        )
        target = batch["deformation"] / deformation_scale
        weight = (batch["target_point_valid"] & batch["point_valid"][:, None])
        weight = weight[..., None].to(decoded.dtype)
        reconstruction = ((decoded - target).square() * weight).sum()
        reconstruction = reconstruction / (weight.sum().clamp_min(1) * 3)
        soft = batch["is_soft"]
        direction = (1 - torch.nn.functional.cosine_similarity(
            (decoded[soft] * weight[soft]).flatten(1),
            (target[soft] * weight[soft]).flatten(1), dim=-1, eps=1e-4,
        )).mean()
        loss = latent_loss + 0.5 * reconstruction + 0.05 * direction
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nonfinite = [name for name, parameter in model.named_parameters()
                     if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
        if nonfinite:
            raise FloatingPointError(json.dumps({"step": step_index, "nonfinite": nonfinite[:12]}))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step_index % args.check_every: continue
        metrics = validate(
            model, autoencoder, validation, encoded_validation, state, abar,
            latent_mean, latent_scale, deformation_scale, args.batch, device, 29,
            args.prediction_type,
        )
        objective = (metrics["soft_deformation_rmse"]
                     + 0.1 * (1 - metrics["soft_direction_cosine"])
                     + 2 * metrics["rigid_false_deformation"]
                     + 0.05 * metrics["soft_latent_x0"])
        improved = objective < best - 1e-4
        if improved: best, stale = objective, 0
        else: stale += 1
        metrics.update(step=step_index, selection_objective=objective,
                       elapsed_minutes=(time.time() - started) / 60)
        curve.append(metrics); print(json.dumps(metrics), flush=True)
        checkpoint = {
            "model": model.state_dict(), "curve": curve, "args": vars(args),
            "latent_mean": latent_mean.cpu(), "latent_scale": latent_scale.cpu(),
            "deformation_scale": deformation_scale.cpu(), "latent_dim": ae_state["latent_dim"],
            "dino_mean": path_state["dino_mean"], "dino_scale": path_state["dino_scale"],
            "architecture": "joint_path_compact_deformation_latent_diffusion_v1",
            "prediction_type": args.prediction_type,
            "latent_normalization": args.latent_normalization,
            "material_labels_are_inputs": False, "deformation_bank": False,
            "sealed_test_used": False,
        }
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step_index}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({
            "experiment": "E7b_latent_diffusion", "curve": curve,
            "best_step": min(curve, key=lambda row: row["selection_objective"])["step"],
            "sealed_test_used": False,
        }, indent=2) + "\n")
        if step_index >= args.minimum_steps and stale >= args.patience: break


if __name__ == "__main__":
    main()
