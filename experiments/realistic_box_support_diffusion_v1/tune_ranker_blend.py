#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .ranker import CandidateRanker
from .train_ranker import normalize_condition, physics_choice


def masked_standardize(value, mask):
    count = mask.sum(-1, keepdim=True).clamp_min(1)
    mean = value.masked_fill(~mask, 0).sum(-1, keepdim=True) / count
    variance = ((value - mean).square().masked_fill(~mask, 0).sum(-1, keepdim=True) / count)
    return (value - mean) / variance.sqrt().clamp_min(1e-4)


def finalize_panel(panel):
    count = panel["episodes"]
    return {"episodes": count} | {
        key: value / max(count, 1) for key, value in panel.items() if key != "episodes"
    }


@torch.no_grad()
def evaluate_alpha(model, bank, state, alpha, device):
    totals = {name: {"rotation": 0.0, "com": 0.0, "invalid": 0.0, "rest": 0.0,
                     "episodes": 0} for name in ("all", "floor", "box")}
    for start in range(0, len(bank["condition"]), 64):
        batch = {key: value[start:start + 64].to(device) for key, value in bank.items()
                 if isinstance(value, torch.Tensor)}
        learned = model(
            normalize_condition(batch["condition"], state), batch["plane_features"],
            batch["plane_mask"], batch["candidate_token"], batch["physics_features"],
        )
        physics_energy = batch["physics_features"][..., :4].sum(-1)
        physics, approved = physics_choice(batch)
        admissible = batch["valid_candidate"] & (batch["physics_features"][..., 5] > 0.5)
        energy = ((1 - alpha) * masked_standardize(physics_energy, admissible)
                  + alpha * masked_standardize(learned, admissible))
        chosen = energy.masked_fill(~admissible, torch.inf).argmin(-1)
        chosen[~approved] = physics[~approved]
        for name, mask in (("all", torch.ones_like(batch["is_box"])),
                           ("floor", ~batch["is_box"]), ("box", batch["is_box"])):
            row = mask.nonzero().flatten()
            if not len(row):
                continue
            pick = chosen[row]; totals[name]["episodes"] += len(row)
            totals[name]["rotation"] += float(batch["rotation_error"][row, pick].sum())
            totals[name]["com"] += float(batch["com_rmse"][row, pick].sum())
            totals[name]["invalid"] += float((~batch["valid_candidate"][row, pick]).sum())
            totals[name]["rest"] += float(batch["physics_features"][row, pick, 5].sum())
    return {name: finalize_panel(total) for name, total in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuning-bank", required=True)
    parser.add_argument("--test-banks", nargs="+", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(); device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tuning = torch.load(args.tuning_bank, map_location="cpu", weights_only=False)
    model = CandidateRanker(tuning["condition"].shape[-1]).to(device)
    model.load_state_dict(state["model"]); model.eval()
    alphas = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    curve = []
    for alpha in alphas:
        panels = evaluate_alpha(model, tuning, state, alpha, device)
        objective = (panels["all"]["rotation"] / state["rotation_scale"]
                     + panels["all"]["com"] / state["com_scale"])
        curve.append({"alpha": alpha, "objective": float(objective), "panels": panels})
    best = min(curve, key=lambda row: row["objective"])
    tests = []
    for path in args.test_banks:
        bank = torch.load(path, map_location="cpu", weights_only=False)
        tests.append({"bank": path, "seed": bank["seed"],
                      "panels": evaluate_alpha(model, bank, state, best["alpha"], device)})
    report = {
        "experiment": "R2_physics_likelihood_blend", "tuning_bank": args.tuning_bank,
        "curve": curve, "selected_alpha": best["alpha"], "tests": tests,
        "physics_constraint_retained": True, "sealed_test_used": False,
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
