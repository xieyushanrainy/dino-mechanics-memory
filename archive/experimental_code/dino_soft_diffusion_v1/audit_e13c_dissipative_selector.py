#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E13c: hard intrinsic physics gate followed by frozen E11d ranking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .audit_e12a_physics_selector import ranker_scores
from .physics_ranker import masked_standardize


def gather(value, index):
    return value.gather(1, index[:, None]).squeeze(1)


def choose(score, cache, relaxation_weight=0.1):
    admissible = cache["admissible"].bool()
    selection_score = (
        masked_standardize(score, admissible)
        - relaxation_weight * masked_standardize(
            cache["terminal_relaxation"].float(), admissible,
        )
    )
    selected = selection_score.masked_fill(~admissible, -torch.inf).argmax(-1)
    # When the strict set is empty, relax support before dissipation and
    # nonpenetration.  Learned evidence breaks ties among equal penalties.
    fallback_penalty = (
        (~cache["nonpenetrating"].bool()).float() * 100
        + cache["apex_excess"].float() * 10
        + (cache["settled"].bool() & ~cache["deformed_support_valid"].bool()).float()
        + 0.1 * cache["terminal_relaxation"].float()
    )
    fallback_score = selection_score - fallback_penalty * 100
    fallback = fallback_score.argmax(-1)
    return torch.where(admissible.any(-1), selected, fallback)


def metrics(cache, index):
    selected = lambda key: gather(cache[key], index)
    soft, rigid = cache["is_soft"], ~cache["is_soft"]
    settled = selected("settled").bool()
    support = selected("deformed_support_valid").bool()
    result = {
        "admissible_rate": float(selected("admissible").bool().float().mean()),
        "apex_valid_rate": float(selected("apex_valid").bool().float().mean()),
        "nonpenetrating_rate": float(selected("nonpenetrating").bool().float().mean()),
        "settled_rate": float(settled.float().mean()),
        "support_if_settled_rate": float((~settled | support).float().mean()),
        "terminal_relaxation": float(selected("terminal_relaxation").mean()),
        "mean_utility": float(selected("utility").mean()),
    }
    if settled.any():
        result["settled_support_margin"] = float(selected("deformed_support_margin")[settled].mean())
    if soft.any():
        result.update({
            "soft_direction": float(selected("direction")[soft].mean()),
            "soft_rmse": float(selected("rmse")[soft].mean()),
            "soft_amplitude": float(selected("amplitude")[soft].mean()),
            "soft_admissible_rate": float(selected("admissible")[soft].bool().float().mean()),
            "soft_apex_valid_rate": float(selected("apex_valid")[soft].bool().float().mean()),
            "soft_settled_rate": float(settled[soft].float().mean()),
            "soft_support_if_settled_rate": float((~settled[soft] | support[soft]).float().mean()),
        })
    if rigid.any():
        result.update({
            "rigid_false_deformation": float(selected("amplitude")[rigid].mean()),
            "rigid_admissible_rate": float(selected("admissible")[rigid].bool().float().mean()),
            "rigid_settled_rate": float(settled[rigid].float().mean()),
            "rigid_support_if_settled_rate": float((~settled[rigid] | support[rigid]).float().mean()),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", default="runs/dino_soft_diffusion_v1/E13c_candidates.pt")
    parser.add_argument("--ranker", default="runs/dino_soft_diffusion_v1/E11d_coupled_ranker_candidate_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E13c_dissipative_selector.json")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(); device = torch.device(args.device)
    candidates = torch.load(args.candidates, map_location="cpu", weights_only=False)
    cache = candidates["validation"]
    checkpoint = torch.load(args.ranker, map_location="cpu", weights_only=False)
    score = ranker_scores(cache, checkpoint, device)
    selections = {
        "first": torch.zeros(len(score), dtype=torch.long),
        "e11d_learned": score.argmax(-1),
        "e13c_hard_gate_then_learned": choose(score, cache),
        "oracle_utility": cache["utility"].argmax(-1),
    }
    report = {
        "experiment": "E13c_intrinsic_dissipative_selector",
        "architecture": "hard nonpenetration/apex/deformed-support gate then candidate ranking with a 0.1 terminal-relaxation tie-break",
        "selection_uses_recorded_future": False,
        "posthoc_pose_or_deformation_projection": False,
        "sealed_test_used": False,
        "validation_episodes": len(score),
        "candidate_coverage": {
            "any_admissible": float(cache["admissible"].bool().any(-1).float().mean()),
            "all_admissible": float(cache["admissible"].bool().all(-1).float().mean()),
            "mean_admissible_fraction": float(cache["admissible"].bool().float().mean()),
            "any_apex_valid": float(cache["apex_valid"].bool().any(-1).float().mean()),
            "any_deformed_support": float(cache["deformed_support_valid"].bool().any(-1).float().mean()),
        },
        "results": {name: metrics(cache, index) for name, index in selections.items()},
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
