#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E12a: restore C1 terminal physics around the frozen E11d ranker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.dino_soft_diffusion_v1.coupled_ranker import CoupledCandidateRanker
from experiments.dino_soft_diffusion_v1.physics_ranker import (
    candidate_physics,
    constrained_choice,
    gather,
)
from experiments.dino_soft_diffusion_v1.train_joint import prepare_joint


def ranker_scores(cache, checkpoint, device):
    model = CoupledCandidateRanker(checkpoint["feature_dim"]).to(device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(cache["candidate"]), 32):
            output.append(model(
                cache["candidate"][start:start + 32].to(device).float(),
                cache["valid"][start:start + 32].to(device),
            ).cpu())
    return torch.cat(output)


def selection_metrics(cache, physics, source, index):
    selected = lambda key: gather(cache[key], index)
    chosen = lambda key: gather(physics[key], index)
    soft, rigid = cache["is_soft"], ~cache["is_soft"]
    target_step = torch.zeros_like(physics["angle"][:, 0])
    target_step[:, 0] = rotation_geodesic(
        source["observed_rotation"], source["rotation"][:, 0],
    ) * 180 / torch.pi
    target_step[:, 1:] = rotation_geodesic(
        source["rotation"][:, 1:], source["rotation"][:, :-1],
    ) * 180 / torch.pi
    selected_angle = chosen("angle")
    spike = selected_angle.amax(-1) > 3 * target_step.amax(-1).clamp_min(1e-3)
    result = {
        "physics_valid_rate": float(chosen("physics_valid").float().mean()),
        "support_valid_rate": float(chosen("support_valid").float().mean()),
        "persistent_rest_rate": float(chosen("rest").any(-1).float().mean()),
        "penetration_rate": float((chosen("gap") < -1e-5).any(-1).float().mean()),
        "tail_speed": float(chosen("speed")[..., -14:].mean()),
        "tail_angular_step_deg": float(selected_angle[..., -14:].mean()),
        "maximum_angular_step_deg": float(selected_angle.amax(-1).mean()),
        "ground_truth_relative_spike_rate": float(spike.float().mean()),
        "positive_tail_gap_radii": float(chosen("gap")[..., -14:].clamp_min(0).mean()),
        "support_margin_radii": float(chosen("support_margin").mean()),
        "support_area_fraction": float(chosen("support_area").mean()),
        "mean_deformation_utility": float(selected("utility").mean()),
        "mean_utility_percentile": float(
            (cache["utility"].argsort(-1).argsort(-1).gather(1, index[:, None]).squeeze(1)
             / max(cache["utility"].shape[1] - 1, 1)).float().mean()
        ),
    }
    if soft.any():
        result.update({
            "soft_direction": float(selected("direction")[soft].mean()),
            "soft_rmse": float(selected("rmse")[soft].mean()),
            "soft_amplitude": float(selected("amplitude")[soft].mean()),
            "soft_physics_valid_rate": float(chosen("physics_valid")[soft].float().mean()),
            "soft_support_valid_rate": float(chosen("support_valid")[soft].float().mean()),
            "soft_tail_speed": float(chosen("speed")[soft, -14:].mean()),
        })
    if rigid.any():
        result.update({
            "rigid_false_deformation": float(selected("amplitude")[rigid].mean()),
            "rigid_physics_valid_rate": float(chosen("physics_valid")[rigid].float().mean()),
            "rigid_support_valid_rate": float(chosen("support_valid")[rigid].float().mean()),
            "rigid_tail_speed": float(chosen("speed")[rigid, -14:].mean()),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--candidates", default="runs/dino_soft_diffusion_v1/E11d_candidates.pt")
    parser.add_argument("--ranker", default="runs/dino_soft_diffusion_v1/E11d_coupled_ranker_candidate_best.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--physics-cache", default="runs/dino_soft_diffusion_v1/E12_physics_cache.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E12a_physics_selector.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--rebuild-physics", action="store_true")
    args = parser.parse_args(); device = torch.device(args.device)
    payload = torch.load(args.data, map_location="cpu", weights_only=False)
    candidates = torch.load(args.candidates, map_location="cpu", weights_only=False)
    state = torch.load(args.c1, map_location="cpu", weights_only=False)
    physics_path = Path(args.physics_cache)
    if args.rebuild_physics or not physics_path.exists():
        physics = {}
        for split in ("train", "validation"):
            rows = prepare_joint(payload[split])
            parts = []
            cache = candidates[split]
            for start in range(0, len(rows["token"]), 16):
                source = {key: value[start:start + 16] for key, value in rows.items()}
                parts.append(candidate_physics(
                    cache["candidate"][start:start + 16, ..., :6], source, state, device,
                ))
                print(json.dumps({"split": split, "episodes": min(start + 16, len(rows["token"]))}), flush=True)
            physics[split] = {
                key: torch.cat([part[key] for part in parts]) for key in parts[0]
            }
        physics_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(physics, physics_path)
    else:
        physics = torch.load(physics_path, map_location="cpu", weights_only=False)

    cache = candidates["validation"]
    source = prepare_joint(payload["validation"])
    score = ranker_scores(
        cache, torch.load(args.ranker, map_location="cpu", weights_only=False), device,
    )
    selections = {
        "first": torch.zeros(len(score), dtype=torch.long),
        "e11d_learned": score.argmax(-1),
        "physics_only": physics["validation"]["energy"].argmin(-1),
    }
    for margin in (0.01, 0.025, 0.05, 0.1, 0.25):
        selections[f"hierarchical_margin_{margin:g}"] = constrained_choice(
            score, physics["validation"], margin,
        )
    report = {
        "experiment": "E12a_C1_constrained_E11d_selection",
        "architecture": "C1 physics trust region followed by frozen E11d learned ranking",
        "selection_uses_recorded_future": False,
        "audit_uses_recorded_future": True,
        "posthoc_pose_projection": False,
        "sealed_test_used": False,
        "validation_episodes": len(score),
        "candidate_physics_coverage": {
            "any_physics_valid": float(physics["validation"]["physics_valid"].any(-1).float().mean()),
            "any_support_valid": float(physics["validation"]["support_valid"].any(-1).float().mean()),
        },
        "results": {
            name: selection_metrics(cache, physics["validation"], source, index)
            for name, index in selections.items()
        },
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
