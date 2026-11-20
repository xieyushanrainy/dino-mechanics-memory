#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E8b: replace oracle contact identity/timing with a learned contact head."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_mechanics_memory.training import seed_all

from .contact_model import (
    ContactDeformationAutoencoder, ContactPatchPredictor,
    contact_features_from_prediction, oracle_floor_contact_features,
)
from .train_joint import deformation_metrics, prepare_joint
from .train_path import normalized_dino


def losses_and_metrics(predictor, autoencoder, batch, clean_path, scale):
    oracle_feature, oracle_profile, oracle_normal, target_weight, _ = oracle_floor_contact_features(batch)
    with torch.no_grad():
        latent = autoencoder.encode(
            batch["deformation"] / scale, batch["point_reference"], batch["point_dino"],
            batch["point_valid"], oracle_feature,
        )
    weight, active, active_logit, _ = predictor(
        clean_path, batch["point_reference"], batch["point_dino"], batch["point_valid"],
        batch["dino_global"], batch["com"], batch["rotation"], batch["radius"],
        batch["physics_boundary_point"],
        batch["point_valid"][:, None].expand_as(batch["target_point_valid"]),
    )
    target_active = (batch["physics_contact"] & batch["valid"]).float()
    valid_frame = batch["valid"].float()
    active_loss = F.binary_cross_entropy_with_logits(
        active_logit, target_active, reduction="none", pos_weight=active_logit.new_tensor(12.0),
    )
    active_loss = (active_loss * valid_frame).sum() / valid_frame.sum().clamp_min(1)
    event = target_active.bool()
    patch_loss = -(target_weight * torch.log(weight.clamp_min(1e-8))).sum(-1)
    patch_loss = patch_loss[event].mean() if event.any() else patch_loss.sum() * 0
    feature, profile, normal = contact_features_from_prediction(
        batch["point_reference"], batch["rotation"], weight, active,
    )
    prediction, _ = autoencoder.decode(
        latent, clean_path, batch["point_reference"], batch["point_dino"],
        batch["point_valid"], feature, profile, normal,
    )
    target = batch["deformation"] / scale
    mask = batch["target_point_valid"] & batch["point_valid"][:, None]
    reconstruction = ((prediction - target).square() * mask[..., None]).sum()
    reconstruction = reconstruction / (mask.sum().clamp_min(1) * 3)
    predicted_active = active >= 0.5; target_bool = target_active.bool()
    tp = (predicted_active & target_bool & batch["valid"]).sum().float()
    fp = (predicted_active & ~target_bool & batch["valid"]).sum().float()
    fn = (~predicted_active & target_bool & batch["valid"]).sum().float()
    anchor_pred = torch.einsum("btn,bni->bti", weight, batch["point_reference"].float())
    anchor_target = torch.einsum("btn,bni->bti", target_weight, batch["point_reference"].float())
    anchor_error = torch.linalg.vector_norm(anchor_pred - anchor_target, dim=-1)
    anchor_error = anchor_error[event].mean() if event.any() else anchor_error.sum() * 0
    return {
        "loss": active_loss + 0.2 * patch_loss + 2.0 * reconstruction,
        "active_loss": active_loss, "patch_loss": patch_loss,
        "reconstruction": reconstruction, "prediction": prediction * scale,
        "tp": tp, "fp": fp, "fn": fn, "anchor_error": anchor_error,
        "mask": mask,
    }


@torch.no_grad()
def validate(predictor, autoencoder, data, state, scale, batch_size, device):
    predictor.eval(); totals = {"tp": 0., "fp": 0., "fn": 0., "anchor": 0., "episodes": 0.}
    deformation_totals = {}; counts = {"soft": 0, "rigid": 0}
    for start in range(0, len(data["token"]), batch_size):
        batch = {key: value[start:start + batch_size].to(device) for key, value in data.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        values = losses_and_metrics(predictor, autoencoder, batch, clean_path, scale)
        totals["tp"] += float(values["tp"]); totals["fp"] += float(values["fp"]); totals["fn"] += float(values["fn"])
        totals["anchor"] += float(values["anchor_error"]) * len(batch["token"]); totals["episodes"] += len(batch["token"])
        metrics = deformation_metrics(values["prediction"], batch["deformation"], values["mask"], batch["is_soft"])
        for key, value in metrics.items():
            cohort = "soft" if key.startswith("soft") else "rigid"
            number = int(batch["is_soft"].sum()) if cohort == "soft" else int((~batch["is_soft"]).sum())
            if number: deformation_totals[key] = deformation_totals.get(key, 0.) + float(value) * number
        counts["soft"] += int(batch["is_soft"].sum()); counts["rigid"] += int((~batch["is_soft"]).sum())
    precision = totals["tp"] / max(totals["tp"] + totals["fp"], 1)
    recall = totals["tp"] / max(totals["tp"] + totals["fn"], 1)
    result = {"contact_precision": precision, "contact_recall": recall,
              "contact_f1": 2 * precision * recall / max(precision + recall, 1e-8),
              "contact_anchor_error_radius": totals["anchor"] / max(totals["episodes"], 1)}
    result.update({key: value / max(counts["soft" if key.startswith("soft") else "rigid"], 1)
                   for key, value in deformation_totals.items()})
    predictor.train(); return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E8b_contact_predictor.json")
    parser.add_argument("--device", default="mps"); parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=16); parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=500); parser.add_argument("--minimum-steps", type=int, default=1500)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args(); seed_all(43); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, validation = prepare_joint(payload["train"]), prepare_joint(payload["validation"])
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    train = normalized_dino(train, path_state["dino_mean"], path_state["dino_scale"])
    validation = normalized_dino(validation, path_state["dino_mean"], path_state["dino_scale"])
    state = torch.load(args.c1, map_location="cpu", weights_only=False)
    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    autoencoder = ContactDeformationAutoencoder(ae_state["latent_dim"]).to(device)
    autoencoder.load_state_dict(ae_state["model"]); autoencoder.eval()
    for parameter in autoencoder.parameters(): parameter.requires_grad_(False)
    scale = ae_state["deformation_scale"].to(device)
    predictor = ContactPatchPredictor().to(device).train()
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(43); output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    curve, best, stale = [], -1., 0; started = time.time()
    for step in range(1, args.steps + 1):
        index = torch.randint(len(train["token"]), (args.batch,), generator=generator)
        batch = {key: value[index].to(device) for key, value in train.items()}
        clean_path = (batch["token"] - state["token_mean"].to(device)) / state["token_scale"].to(device)
        values = losses_and_metrics(predictor, autoencoder, batch, clean_path, scale)
        optimizer.zero_grad(set_to_none=True); values["loss"].backward()
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0); optimizer.step()
        if step % args.check_every: continue
        metrics = validate(predictor, autoencoder, validation, state, scale, args.batch, device)
        score = metrics["contact_f1"] + metrics["soft_direction_cosine"]
        improved = score > best + 1e-4
        if improved: best, stale = score, 0
        else: stale += 1
        metrics.update(step=step, selection_score=score, elapsed_minutes=(time.time() - started) / 60)
        curve.append(metrics); print(json.dumps(metrics), flush=True)
        checkpoint = {"model": predictor.state_dict(), "curve": curve, "args": vars(args),
                      "architecture": "contact_patch_predictor_v1", "teacher_forced_clean_path": True,
                      "oracle_contact_at_inference": False, "sealed_test_used": False}
        torch.save(checkpoint, output.with_name(f"{output.stem}_step{step}.pt"))
        if improved: torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
        output.write_text(json.dumps({"experiment": "E8b_contact_predictor", "curve": curve,
                                      "best_step": max(curve, key=lambda row: row["selection_score"])["step"],
                                      "sealed_test_used": False}, indent=2) + "\n")
        if step >= args.minimum_steps and stale >= args.patience: break


if __name__ == "__main__": main()
