#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E8a: oracle-contact coordinate feasibility for compact deformation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.training import seed_all

from .contact_model import ContactDeformationAutoencoder, oracle_floor_contact_features
from .train_joint import deformation_metrics, prepare_joint
from .train_path import normalized_dino


def contact_diagnostics(prediction, target, patch, mask, soft):
    valid = mask[..., None].to(prediction.dtype)
    energy = prediction.square().sum(-1) * mask
    target_energy = target.square().sum(-1) * mask
    patch_mass = (energy * patch).sum((1, 2)) / energy.sum((1, 2)).clamp_min(1e-8)
    target_mass = (target_energy * patch).sum((1, 2)) / target_energy.sum((1, 2)).clamp_min(1e-8)
    return {
        "soft_contact_energy_fraction": patch_mass[soft].mean(),
        "soft_target_contact_energy_fraction": target_mass[soft].mean(),
    }


@torch.no_grad()
def validate(model, data, state, deformation_scale, batch_size, device):
    model.eval(); totals = {}; counts = {"soft": 0, "rigid": 0}
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        target = batch["deformation"] / deformation_scale
        feature, profile, normal, _, _ = oracle_floor_contact_features(batch)
        prediction, latent, _ = model(
            target, clean_path, batch["point_reference"], batch["point_dino"],
            batch["point_valid"], feature, profile, normal,
        )
        physical = prediction * deformation_scale
        mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        metrics = deformation_metrics(physical, batch["deformation"], mask, batch["is_soft"])
        metrics.update(contact_diagnostics(
            physical, batch["deformation"], profile.squeeze(-1), mask, batch["is_soft"],
        ))
        for key, value in metrics.items():
            cohort = "soft" if key.startswith("soft") else "rigid"
            number = int(batch["is_soft"].sum()) if cohort == "soft" else int((~batch["is_soft"]).sum())
            if number: totals[key] = totals.get(key, 0.0) + float(value) * number
        counts["soft"] += int(batch["is_soft"].sum()); counts["rigid"] += int((~batch["is_soft"]).sum())
    model.train()
    return {key: value / max(counts["soft" if key.startswith("soft") else "rigid"], 1)
            for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder.json")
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

    model = ContactDeformationAutoencoder(args.latent_dim).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(42)
    soft_index = train["is_soft"].nonzero().flatten(); rigid_index = (~train["is_soft"]).nonzero().flatten()
    half = args.batch // 2; output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0; started = time.time()
    for step in range(1, args.steps + 1):
        si = soft_index[torch.randint(len(soft_index), (half,), generator=generator)]
        ri = rigid_index[torch.randint(len(rigid_index), (args.batch - half,), generator=generator)]
        index = torch.cat((si, ri))[torch.randperm(args.batch, generator=generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        target = batch["deformation"] / deformation_scale.to(device)
        feature, profile, normal, _, _ = oracle_floor_contact_features(batch)
        prediction, latent, compression = model(
            target, clean_path, batch["point_reference"], batch["point_dino"],
            batch["point_valid"], feature, profile, normal,
        )
        mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        weight = mask[..., None].to(prediction.dtype)
        reconstruction = ((prediction - target).square() * weight).sum() / (weight.sum().clamp_min(1) * 3)
        soft = batch["is_soft"]; pv = prediction[soft] * weight[soft]; tv = target[soft] * weight[soft]
        direction = (1 - torch.nn.functional.cosine_similarity(
            pv.flatten(1), tv.flatten(1), dim=-1, eps=1e-4,
        )).mean()
        predicted_amplitude = torch.sqrt(pv.square().sum((1, 2, 3)) / (weight[soft].sum((1, 2, 3)).clamp_min(1) * 3) + 1e-8)
        target_amplitude = torch.sqrt(tv.square().sum((1, 2, 3)) / (weight[soft].sum((1, 2, 3)).clamp_min(1) * 3) + 1e-8)
        amplitude = torch.nn.functional.smooth_l1_loss(predicted_amplitude, target_amplitude, beta=0.1)
        contact_energy = prediction.square().sum(-1)
        contact_fraction = (contact_energy * profile.squeeze(-1)).sum((1, 2)) / contact_energy.sum((1, 2)).clamp_min(1e-8)
        contact_loss = torch.relu(0.25 - contact_fraction[soft]).square().mean()
        inactive = (~batch["physics_contact"] & batch["valid"])[..., None, None]
        inactive_compression = (compression.square() * inactive).mean()
        loss = (reconstruction + 0.1 * direction + 0.1 * amplitude
                + 0.05 * contact_loss + 0.01 * inactive_compression + 1e-4 * latent.square().mean())
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step % args.check_every: continue
        metrics = validate(model, validation, state, deformation_scale.to(device), args.batch, device)
        objective = metrics["soft_deformation_rmse"] + 0.1 * (1 - metrics["soft_direction_cosine"]) + 2 * metrics["rigid_false_deformation"]
        improved = objective < best - 1e-4
        if improved: best, stale = objective, 0
        else: stale += 1
        metrics.update(step=step, selection_objective=objective, elapsed_minutes=(time.time() - started) / 60)
        curve.append(metrics); print(json.dumps(metrics), flush=True)
        checkpoint = {
            "model": model.state_dict(), "curve": curve, "args": vars(args),
            "deformation_scale": deformation_scale, "latent_dim": args.latent_dim,
            "dino_mean": path_state["dino_mean"], "dino_scale": path_state["dino_scale"],
            "architecture": "contact_centred_deformation_autoencoder_v1",
            "oracle_contact": True, "contact_uses_deformation_target": False,
            "material_labels_are_inputs": False, "deformation_bank": False, "sealed_test_used": False,
        }
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({"experiment": "E8a_contact_autoencoder", "curve": curve,
                                      "best_step": min(curve, key=lambda row: row["selection_objective"])["step"],
                                      "sealed_test_used": False}, indent=2) + "\n")
        if step >= args.minimum_steps and stale >= args.patience: break


if __name__ == "__main__":
    main()
