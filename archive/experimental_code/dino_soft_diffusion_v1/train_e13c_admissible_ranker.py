#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""Train candidate-only ranking inside E13's intrinsic physics gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from dino_mechanics_memory.training import seed_all

from .audit_e13c_dissipative_selector import choose, metrics
from .coupled_ranker import CoupledCandidateRanker, feature_slice


@torch.no_grad()
def evaluate(model, cache, device):
    feature = feature_slice(cache, "candidate")
    scores = []
    model.eval()
    for start in range(0, len(feature), 32):
        scores.append(model(
            feature[start:start + 32].to(device).float(),
            cache["valid"][start:start + 32].to(device),
        ).cpu())
    score = torch.cat(scores)
    result = metrics(cache, choose(score, cache))
    model.train()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", default="runs/dino_soft_diffusion_v1/E13c_candidates.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E13c_admissible_ranker.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=250)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1314)
    args = parser.parse_args(); seed_all(args.seed); device = torch.device(args.device)
    payload = torch.load(args.candidates, map_location="cpu", weights_only=False)
    train, validation = payload["train"], payload["validation"]
    feature = feature_slice(train, "candidate")
    model = CoupledCandidateRanker(feature.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    best, best_state, curve = -torch.inf, None, []
    for step in range(1, args.steps + 1):
        index = torch.randint(len(feature), (args.batch,), generator=generator)
        batch_feature = feature[index].to(device).float()
        valid = train["valid"][index].to(device)
        admissible = train["admissible"][index].to(device).bool()
        no_admissible = ~admissible.any(-1)
        admissible[no_admissible] = True
        utility = train["utility"][index].to(device)
        target = (utility / args.temperature).masked_fill(~admissible, -torch.inf)
        probability = torch.softmax(target, -1)
        score = model(batch_feature, valid)
        log_probability = torch.log_softmax(
            score.masked_fill(~admissible, -torch.inf), -1,
        )
        listwise = -(probability[admissible] * log_probability[admissible]).sum()
        listwise = listwise / len(index)
        centred_score = score - score.mean(-1, keepdim=True)
        centred_target = utility - utility.mean(-1, keepdim=True)
        regression = F.smooth_l1_loss(
            centred_score[admissible], centred_target[admissible],
        )
        loss = listwise + 0.25 * regression
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step % args.check_every:
            continue
        result = evaluate(model, validation, device)
        objective = result["soft_direction"] - 2 * result["rigid_false_deformation"]
        result.update(step=step, loss=float(loss.detach()), objective=objective)
        curve.append(result); print(json.dumps(result), flush=True)
        if objective > best:
            best = objective
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    result = evaluate(model, validation, device)
    checkpoint = {
        "model": best_state, "feature_dim": feature.shape[-1],
        "architecture": "candidate_only_ranker_inside_intrinsic_physics_gate_v1",
        "curve": curve, "metrics": result, "oracle_inputs_at_inference": False,
        "training_labels_use_recorded_future": True, "sealed_test_used": False,
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output.with_name(f"{output.stem}_best.pt"))
    report = {
        "experiment": "E13c_admissibility_constrained_candidate_ranking",
        "best_step": max(curve, key=lambda row: row["objective"])["step"],
        "curve": curve, "validation": result,
        "selection_uses_recorded_future": False,
        "posthoc_pose_or_deformation_projection": False,
        "sealed_test_used": False,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
