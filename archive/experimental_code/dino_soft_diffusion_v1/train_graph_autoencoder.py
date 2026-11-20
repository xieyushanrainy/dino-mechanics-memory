#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E10a: contact-rooted multiscale graph deformation representation ceiling."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.training import seed_all

from .contact_model import ContactDeformationAutoencoder, oracle_floor_contact_features
from .graph_model import ContactGraphRefiner, ContactRootedGraphAutoencoder, multiscale_knn
from .train_joint import deformation_metrics, prepare_joint
from .train_path import normalized_dino


def add_graph(data, short_k, long_k):
    short, long = multiscale_knn(data["point_reference"], data["point_valid"], short_k, long_k)
    data["graph_short"], data["graph_long"] = short.cpu(), long.cpu()
    return data


@torch.no_grad()
def validate(model, data, state, scale, batch_size, device):
    model.eval(); totals = {}; counts = {"soft": 0, "rigid": 0}
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        target = batch["deformation"] / scale
        feature, _, _, _, _ = oracle_floor_contact_features(batch)
        prediction, _ = model(
            target, clean_path, batch["point_reference"], batch["point_dino"],
            batch["point_valid"], feature, batch["graph_short"], batch["graph_long"],
        )
        physical = prediction * scale
        mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        metrics = deformation_metrics(physical, batch["deformation"], mask, batch["is_soft"])
        for key, value in metrics.items():
            cohort = "soft" if key.startswith("soft") else "rigid"
            number = int(batch["is_soft"].sum()) if cohort == "soft" else int((~batch["is_soft"]).sum())
            if number:
                totals[key] = totals.get(key, 0.0) + float(value) * number
        counts["soft"] += int(batch["is_soft"].sum())
        counts["rigid"] += int((~batch["is_soft"]).sum())
    model.train()
    return {key: value / max(counts["soft" if key.startswith("soft") else "rigid"], 1)
            for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E10a_graph_autoencoder.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--minimum-steps", type=int, default=1500)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--latent-dim", type=int, default=24)
    parser.add_argument("--short-k", type=int, default=8)
    parser.add_argument("--long-k", type=int, default=24)
    parser.add_argument("--base-autoencoder", default="")
    args = parser.parse_args(); seed_all(47); device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, validation = prepare_joint(payload["train"]), prepare_joint(payload["validation"])
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    train = add_graph(normalized_dino(train, path_state["dino_mean"], path_state["dino_scale"]), args.short_k, args.long_k)
    validation = add_graph(normalized_dino(validation, path_state["dino_mean"], path_state["dino_scale"]), args.short_k, args.long_k)
    state = torch.load(args.c1, map_location="cpu", weights_only=False)
    soft_mask = train["is_soft"][:, None, None] & train["target_point_valid"]
    scale = torch.sqrt(
        (train["deformation"].square() * soft_mask[..., None]).sum()
        / (soft_mask.sum().clamp_min(1) * 3)
    ).clamp_min(0.005).reshape(1, 1, 1, 1)

    if args.base_autoencoder:
        base_state = torch.load(args.base_autoencoder, map_location="cpu", weights_only=False)
        base = ContactDeformationAutoencoder(base_state["latent_dim"])
        base.load_state_dict(base_state["model"])
        model = ContactGraphRefiner(base).to(device).train()
    else:
        model = ContactRootedGraphAutoencoder(args.latent_dim).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(47)
    soft_index = train["is_soft"].nonzero().flatten()
    rigid_index = (~train["is_soft"]).nonzero().flatten()
    half = args.batch // 2; output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], float("inf"), 0; started = time.time()
    for step in range(1, args.steps + 1):
        si = soft_index[torch.randint(len(soft_index), (half,), generator=generator)]
        ri = rigid_index[torch.randint(len(rigid_index), (args.batch - half,), generator=generator)]
        index = torch.cat((si, ri))[torch.randperm(args.batch, generator=generator)]
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        target = batch["deformation"] / scale.to(device)
        feature, _, _, _, _ = oracle_floor_contact_features(batch)
        prediction, latent = model(
            target, clean_path, batch["point_reference"], batch["point_dino"],
            batch["point_valid"], feature, batch["graph_short"], batch["graph_long"],
        )
        mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        weight = mask[..., None].to(prediction.dtype)
        reconstruction = ((prediction - target).square() * weight).sum() / (weight.sum().clamp_min(1) * 3)
        soft = batch["is_soft"]
        pv, tv, sw = prediction[soft] * weight[soft], target[soft] * weight[soft], weight[soft]
        direction = (1 - torch.nn.functional.cosine_similarity(
            pv.flatten(1), tv.flatten(1), dim=-1, eps=1e-4,
        )).mean()
        pa = torch.sqrt(pv.square().sum((1, 2, 3)) / (sw.sum((1, 2, 3)).clamp_min(1) * 3) + 1e-8)
        ta = torch.sqrt(tv.square().sum((1, 2, 3)) / (sw.sum((1, 2, 3)).clamp_min(1) * 3) + 1e-8)
        amplitude = torch.nn.functional.smooth_l1_loss(pa, ta, beta=0.1)
        loss = reconstruction + 0.1 * direction + 0.1 * amplitude + 1e-4 * latent.square().mean()
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step % args.check_every:
            continue
        metrics = validate(model, validation, state, scale.to(device), args.batch, device)
        objective = metrics["soft_deformation_rmse"] + 0.1 * (1 - metrics["soft_direction_cosine"]) + 2 * metrics["rigid_false_deformation"]
        improved = objective < best - 1e-4
        if improved: best, stale = objective, 0
        else: stale += 1
        metrics.update(step=step, selection_objective=objective, elapsed_minutes=(time.time() - started) / 60)
        curve.append(metrics); print(json.dumps(metrics), flush=True)
        checkpoint = {
            "model": model.state_dict(), "curve": curve, "args": vars(args),
            "deformation_scale": scale, "latent_dim": args.latent_dim,
            "dino_mean": path_state["dino_mean"], "dino_scale": path_state["dino_scale"],
            "architecture": (
                "contact_rooted_multiscale_graph_residual_refiner_v1"
                if args.base_autoencoder else "contact_rooted_multiscale_graph_autoencoder_v1"
            ),
            "oracle_contact": True, "contact_uses_deformation_target": False,
            "material_labels_are_inputs": False, "deformation_bank": False,
            "sealed_test_used": False,
        }
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({
            "experiment": "E10a_graph_autoencoder", "curve": curve,
            "best_step": min(curve, key=lambda row: row["selection_objective"])["step"],
            "sealed_test_used": False,
        }, indent=2) + "\n")
        if step >= args.minimum_steps and stale >= args.patience:
            break


if __name__ == "__main__":
    main()
