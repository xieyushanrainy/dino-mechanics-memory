#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E12b: observation-conditioned C1 physics around frozen E11d ranking."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from dino_mechanics_memory.training import seed_all
from experiments.dino_soft_diffusion_v1.audit_e12a_physics_selector import (
    ranker_scores,
    selection_metrics,
)
from experiments.dino_soft_diffusion_v1.physics_ranker import (
    SettlingExpectationHead,
    state_aware_choice,
)
from experiments.dino_soft_diffusion_v1.train_joint import prepare_joint


def binary_metrics(logit, target):
    probability = torch.sigmoid(logit)
    prediction = probability >= 0.5
    positive = target
    negative = ~target
    if positive.any() and negative.any():
        comparison = probability[positive][:, None] - probability[negative][None]
        auc = (comparison.gt(0).float() + 0.5 * comparison.eq(0).float()).mean()
    else:
        auc = probability.new_zeros(())
    return {
        "accuracy": float((prediction == target).float().mean()),
        "positive_recall": float(prediction[positive].float().mean()) if positive.any() else 0.0,
        "negative_recall": float((~prediction[negative]).float().mean()) if negative.any() else 0.0,
        "auc": float(auc),
        "mean_probability": float(probability.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--candidates", default="runs/dino_soft_diffusion_v1/E11d_candidates.pt")
    parser.add_argument("--physics", default="runs/dino_soft_diffusion_v1/E12_physics_cache.pt")
    parser.add_argument("--ranker", default="runs/dino_soft_diffusion_v1/E11d_coupled_ranker_candidate_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E12b_state_aware_ranker.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1202)
    args = parser.parse_args(); seed_all(args.seed); device = torch.device(args.device)
    payload = torch.load(args.data, map_location="cpu", weights_only=False)
    candidates = torch.load(args.candidates, map_location="cpu", weights_only=False)
    physics = torch.load(args.physics, map_location="cpu", weights_only=False)
    source = {split: prepare_joint(payload[split]) for split in ("train", "validation")}
    target = {
        split: (source[split]["physics_rest"] & source[split]["valid"]).any(-1)
        for split in ("train", "validation")
    }

    visual_dim = candidates["train"]["global_visual"].shape[-1]
    model = SettlingExpectationHead(visual_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    best_loss = float("inf"); best_state = None; curve = []
    positive_fraction = float(target["train"].float().mean())
    positive_weight = torch.tensor(
        (1 - positive_fraction) / max(positive_fraction, 1e-6), device=device,
    )
    for step in range(1, args.steps + 1):
        index = torch.randint(len(target["train"]), (args.batch,), generator=generator)
        logit = model(candidates["train"]["global_visual"][index].to(device).float())
        label = target["train"][index].to(device).float()
        loss = F.binary_cross_entropy_with_logits(logit, label, pos_weight=positive_weight)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if step % 100:
            continue
        model.eval()
        with torch.no_grad():
            validation_logit = model(candidates["validation"]["global_visual"].to(device).float())
            validation_loss = F.binary_cross_entropy_with_logits(
                validation_logit, target["validation"].to(device).float(),
                pos_weight=positive_weight,
            )
        row = {
            "step": step, "train_loss": float(loss.detach()),
            "validation_loss": float(validation_loss.detach()),
        }
        row.update(binary_metrics(validation_logit.cpu(), target["validation"]))
        curve.append(row); print(json.dumps(row), flush=True)
        if float(validation_loss) < best_loss:
            best_loss = float(validation_loss)
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        model.train()
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        probability = {
            split: torch.sigmoid(model(candidates[split]["global_visual"].to(device).float())).cpu()
            for split in ("train", "validation")
        }

    frozen_ranker = torch.load(args.ranker, map_location="cpu", weights_only=False)
    learned_score = ranker_scores(candidates["validation"], frozen_ranker, device)
    results = {}
    choices = {}
    for jitter_weight, settling_weight in itertools.product(
        (0.0, 0.05, 0.1, 0.2), (0.0, 0.1, 0.25, 0.5, 1.0),
    ):
        choice, _ = state_aware_choice(
            learned_score, physics["validation"], probability["validation"],
            jitter_weight, settling_weight,
        )
        name = f"j{jitter_weight:g}_s{settling_weight:g}"
        choices[name] = choice
        results[name] = selection_metrics(
            candidates["validation"], physics["validation"],
            source["validation"], choice,
        )

    # Select the most physical arm that preserves at least 95% of E11d's soft
    # direction. This gate is declared before inspecting test and keeps model
    # selection on validation.
    baseline_direction = results["j0_s0"]["soft_direction"]
    eligible = {
        name: metrics for name, metrics in results.items()
        if metrics["soft_direction"] >= 0.95 * baseline_direction
    }
    selected_name = max(
        eligible,
        key=lambda name: (
            eligible[name]["physics_valid_rate"]
            + 0.5 * eligible[name]["support_valid_rate"]
            - eligible[name]["tail_speed"]
            - eligible[name]["maximum_angular_step_deg"] / 180
        ),
    )
    checkpoint = {
        "model": best_state, "visual_dim": visual_dim,
        "selected_jitter_weight": float(selected_name.split("_")[0][1:]),
        "selected_settling_weight": float(selected_name.split("_")[1][1:]),
        "settling_metrics": binary_metrics(
            torch.logit(probability["validation"].clamp(1e-5, 1 - 1e-5)),
            target["validation"],
        ),
        "curve": curve,
        "architecture": "frozen_E11d_plus_DINO_settling_head_and_C1_candidate_energy",
        "oracle_inputs_at_inference": False,
        "posthoc_pose_projection": False,
        "sealed_test_used": False,
    }
    checkpoint_path = Path(args.output).with_name(Path(args.output).stem + "_best.pt")
    torch.save(checkpoint, checkpoint_path)
    report = {
        "experiment": "E12b_state_aware_physics_ranking",
        "selected": selected_name,
        "settling_head": checkpoint["settling_metrics"],
        "validation_episodes": len(target["validation"]),
        "selection_uses_recorded_future": False,
        "training_labels_use_recorded_terminal_state": True,
        "posthoc_pose_projection": False,
        "sealed_test_used": False,
        "results": results,
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected": selected_name, "metrics": results[selected_name]}, indent=2))


if __name__ == "__main__":
    main()
