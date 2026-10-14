#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.training import seed_all

from .ranker import CandidateRanker


def normalize_condition(condition, state):
    return ((condition - state["condition_mean"].to(condition.device))
            / state["condition_scale"].to(condition.device))


def physics_choice(bank):
    feature = bank["physics_features"]
    score = feature[..., :4].sum(-1) + (~bank["valid_candidate"]).float() * 100
    admissible = bank["valid_candidate"] & (feature[..., 5] > 0.5)
    approved = admissible.sum(-1) >= 4
    masked = score.masked_fill(~admissible, torch.inf)
    selected = masked.argmin(-1)
    selected[~approved] = score[~approved].argmin(-1)
    return selected, approved


@torch.no_grad()
def evaluate(model, bank, state, rotation_scale, com_scale, device):
    model.eval()
    keys = (
        "physics_rotation", "learned_rotation", "physics_com", "learned_com",
        "physics_invalid", "learned_invalid", "physics_rest", "learned_rest",
    )
    totals = {name: {key: 0.0 for key in keys} | {"episodes": 0}
              for name in ("all", "floor", "box")}
    for start in range(0, len(bank["condition"]), 64):
        batch = {key: value[start:start + 64].to(device) for key, value in bank.items()
                 if isinstance(value, torch.Tensor)}
        energy = model(
            normalize_condition(batch["condition"], state), batch["plane_features"],
            batch["plane_mask"], batch["candidate_token"], batch["physics_features"],
        )
        physics, approved = physics_choice(batch)
        admissible = batch["valid_candidate"] & (batch["physics_features"][..., 5] > 0.5)
        learned = energy.masked_fill(~admissible, torch.inf).argmin(-1)
        learned[~approved] = physics[~approved]
        for name, mask in (("all", torch.ones_like(batch["is_box"])),
                           ("floor", ~batch["is_box"]), ("box", batch["is_box"])):
            if not mask.any():
                continue
            row = mask.nonzero().flatten()
            totals[name]["episodes"] += len(row)
            for prefix, choice in (("physics", physics), ("learned", learned)):
                selected = choice[row]
                totals[name][f"{prefix}_rotation"] += float(
                    batch["rotation_error"][row, selected].sum())
                totals[name][f"{prefix}_com"] += float(batch["com_rmse"][row, selected].sum())
                totals[name][f"{prefix}_invalid"] += float(
                    (~batch["valid_candidate"][row, selected]).sum())
                totals[name][f"{prefix}_rest"] += float(
                    batch["physics_features"][row, selected, 5].sum())
    model.train()
    panels = {}
    for name, total in totals.items():
        count = total.pop("episodes")
        panels[name] = {"episodes": count} | {
            key: value / max(count, 1) for key, value in total.items()
        }
    return {"panels": panels, "rotation_scale": rotation_scale, "com_scale": com_scale}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-bank", default="runs/realistic_box_support_diffusion_v1/R1_train_bank.pt")
    parser.add_argument("--validation-bank", default="runs/realistic_box_support_diffusion_v1/R1_validation_bank.pt")
    parser.add_argument("--diffusion-checkpoint", default="runs/realistic_box_support_diffusion_v1/B1_fixed_best.pt")
    parser.add_argument("--output", default="runs/realistic_box_support_diffusion_v1/R1_ranker.pt")
    parser.add_argument("--report", default="runs/realistic_box_support_diffusion_v1/R1_ranker.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--rotation-weight", type=float, default=1.0)
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)
    train = torch.load(args.train_bank, map_location="cpu", weights_only=False)
    validation = torch.load(args.validation_bank, map_location="cpu", weights_only=False)
    state = torch.load(args.diffusion_checkpoint, map_location="cpu", weights_only=False)
    normalization = {key: state[key].cpu() for key in ("condition_mean", "condition_scale")}
    rotation_scale = float(train["rotation_error"].median().clamp_min(1))
    com_scale = float(train["com_rmse"].median().clamp_min(1e-3))
    model = CandidateRanker(train["condition"].shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(42)
    best = float("inf"); curve = []
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(train["condition"]), generator=generator)
        running = 0.0
        model.train()
        for start in range(0, len(order), args.batch):
            index = order[start:start + args.batch]
            batch = {key: value[index].to(device) for key, value in train.items()
                     if isinstance(value, torch.Tensor)}
            energy = model(
                normalize_condition(batch["condition"], normalization), batch["plane_features"],
                batch["plane_mask"], batch["candidate_token"], batch["physics_features"],
            )
            quality = (args.rotation_weight * batch["rotation_error"] / rotation_scale
                       + batch["com_rmse"] / com_scale)
            admissible = batch["valid_candidate"] & (batch["physics_features"][..., 5] > 0.5)
            enough = admissible.sum(-1) >= 2
            target_mask = torch.where(enough[:, None], admissible, batch["valid_candidate"])
            supervised = target_mask.any(-1)
            if not supervised.any():
                continue
            energy = energy[supervised]
            quality = quality[supervised]
            target_mask = target_mask[supervised]
            target = torch.softmax(
                (-quality / args.temperature).masked_fill(~target_mask, -torch.inf), -1,
            )
            loss = -(target * torch.log_softmax(-energy, -1)).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            running += float(loss.detach()) * int(supervised.sum())
        if epoch == 1 or epoch % 5 == 0:
            metrics = evaluate(
                model, validation, normalization, rotation_scale, com_scale, device,
            )
            panel = metrics["panels"]["all"]
            objective = panel["learned_rotation"] / rotation_scale + panel["learned_com"] / com_scale
            row = {"epoch": epoch, "train_listwise": running / len(order),
                   "validation_objective": objective, **metrics}
            curve.append(row); print(json.dumps(row), flush=True)
            if objective < best:
                best = objective
                torch.save({
                    "model": model.state_dict(), "condition_mean": normalization["condition_mean"],
                    "condition_scale": normalization["condition_scale"],
                    "rotation_scale": rotation_scale, "com_scale": com_scale,
                    "args": vars(args), "sealed_test_used": False,
                }, args.output)
    best_row = min(curve, key=lambda row: row["validation_objective"])
    Path(args.report).write_text(json.dumps({
        "experiment": "R1_observation_conditioned_candidate_ranker", "curve": curve,
        "best": best_row, "physics_constraint_retained": True, "sealed_test_used": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
