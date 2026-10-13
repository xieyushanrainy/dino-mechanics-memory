#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

def physics_choice(bank):
    feature = bank["physics_features"]
    score = feature[..., :4].sum(-1) + (~bank["valid_candidate"]).float() * 100
    admissible = bank["valid_candidate"] & (feature[..., 5] > 0.5)
    approved = admissible.sum(-1) >= 4
    selected = score.masked_fill(~admissible, torch.inf).argmin(-1)
    selected[~approved] = score[~approved].argmin(-1)
    return selected, approved


def summarize(path: str) -> dict:
    bank = torch.load(path, map_location="cpu", weights_only=False)
    chosen, approved = physics_choice(bank)
    row = torch.arange(len(chosen))
    feature = bank["physics_features"][row, chosen]
    box = bank["is_box"]
    panels = {}
    for name, mask in (("all", torch.ones_like(box)), ("floor", ~box), ("box", box)):
        if not mask.any():
            continue
        panels[name] = {
            "episodes": int(mask.sum()),
            "valid_fraction": float(bank["valid_candidate"][row, chosen][mask].float().mean()),
            "consensus_fraction": float(approved[mask].float().mean()),
            "rest_event_fraction": float(feature[mask, 5].mean()),
            "tail_speed": float(feature[mask, 0].mean()),
            "tail_angular_fraction": float(feature[mask, 1].mean()),
            "positive_tail_gap": float(feature[mask, 2].mean()),
            "maximum_angular_fraction": float(feature[mask, 3].mean()),
        }
    return {
        "bank": path, "box_scale": bank.get("box_scale", 1.0),
        "wall_only": bank.get("wall_only", False), "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("banks", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {
        "experiment": "B2_counterfactual_boundary_generalization",
        "note": "Counterfactual colliders have no ground-truth future; only intrinsic physics metrics are reported.",
        "sealed_test_used": False,
        "conditions": [summarize(path) for path in args.banks],
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
