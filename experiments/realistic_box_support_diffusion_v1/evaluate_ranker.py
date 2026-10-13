#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .ranker import CandidateRanker
from .train_ranker import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("banks", nargs="+")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(); device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    results = []
    for path in args.banks:
        bank = torch.load(path, map_location="cpu", weights_only=False)
        model = CandidateRanker(bank["condition"].shape[-1]).to(device)
        model.load_state_dict(state["model"])
        metrics = evaluate(
            model, bank, state, state["rotation_scale"], state["com_scale"], device,
        )
        results.append({"bank": path, "seed": bank["seed"], **metrics})
    report = {
        "experiment": "R1b_ranker_seed_robustness", "checkpoint": args.checkpoint,
        "physics_constraint_retained": True, "sealed_test_used": False,
        "results": results,
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
