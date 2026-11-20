#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""Matched E1 audit: frozen C1, DINO extension, and shuffled-DINO control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule

from .model import ProtectedDinoPathDenoiser, load_c1
from .train_path import normalized_dino, prepare, validate


class BaseAdapter(nn.Module):
    def __init__(self, base):
        super().__init__(); self.base = base

    def forward(self, noisy, step, condition, plane_token, plane_mask, dino_global):
        del dino_global
        return self.base(noisy, step, condition, plane_token, plane_mask)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--checkpoint", default="runs/dino_soft_diffusion_v1/E1_dino_path_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E1_dino_path_audit.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args(); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train, validation = prepare(payload["train"]), prepare(payload["validation"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    dino_mean, dino_scale = checkpoint["dino_mean"], checkpoint["dino_scale"]
    validation = normalized_dino(validation, dino_mean, dino_scale)
    state = torch.load(args.c1, map_location=device, weights_only=False)
    frames = validation["token"].shape[1]
    condition_dim = validation["condition"].shape[-1] + 5
    base = load_c1(state, condition_dim, frames, device)
    extended = ProtectedDinoPathDenoiser(
        base, 6, condition_dim, validation["dino_global"].shape[-1], frames,
    ).to(device)
    extended.load_state_dict(checkpoint["model"])
    _, abar = cosine_schedule(30, device)
    baseline = validate(BaseAdapter(base), validation, state, abar, args.batch, args.samples, device)
    learned = validate(extended, validation, state, abar, args.batch, args.samples, device)
    shuffled = {key: value.clone() for key, value in validation.items()}
    generator = torch.Generator().manual_seed(20261014)
    shuffled["dino_global"] = shuffled["dino_global"][torch.randperm(
        len(shuffled["dino_global"]), generator=generator,
    )]
    shuffled_result = validate(
        extended, shuffled, state, abar, args.batch, args.samples, device,
    )
    result = {
        "experiment": "E1_dino_path_audit",
        "checkpoint": args.checkpoint,
        "samples": args.samples,
        "selection": "unguided null-plan first sample; no oracle labels",
        "baseline_c1": baseline,
        "direct_dino": learned,
        "shuffled_dino": shuffled_result,
        "sealed_test_used": False,
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
