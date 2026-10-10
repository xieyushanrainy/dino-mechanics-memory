#!/usr/bin/env python3
"""Evaluate a saved SE(3) diffusion checkpoint with physical path metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .core import TemporalDenoiser
from .train_kubric import evaluate, stack


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--eval-batch", type=int, default=4)
    parser.add_argument("--arm", choices=("rotation", "se3"), default="se3")
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validation = stack(payload["validation"], args.arm == "se3")
    state = checkpoint["model"]
    width = state["frame"].shape[1]
    blocks = len({key.split(".")[1] for key in state if key.startswith("blocks.")})
    model = TemporalDenoiser(
        validation["token"].shape[-1], validation["condition"].shape[-1],
        validation["token"].shape[1], width, blocks,
    ).to(args.device)
    model.load_state_dict(state)
    args.frames = model.frames
    args.diffusion_steps = checkpoint["report"]["diffusion_steps"]
    generator = torch.Generator(device=args.device).manual_seed(1042)
    metrics = evaluate(
        model, validation, checkpoint["token_mean"].to(args.device),
        checkpoint["token_scale"].to(args.device),
        checkpoint["condition_mean"].to(args.device),
        checkpoint["condition_scale"].to(args.device), args,
        torch.device(args.device), generator,
    )
    report = {
        "probe": "diffusion_physics_evaluation_v1", "samples": args.samples,
        "validation_episodes": len(payload["validation"]),
        "sealed_test_used": False, "metrics": metrics,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
