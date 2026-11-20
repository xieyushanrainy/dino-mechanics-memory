#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""Matched validation audit for an E16 consolidated checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule

from .consolidated_model import ConsolidatedPhysicsDiffusion
from .train_coupled_generation import add_dissipation_targets
from .train_joint import prepare_joint
from .train_patch_wrench_generation import patch_wrench_targets
from .train_path import normalized_dino
from .train_consolidated import full_reverse_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args(); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    rows = payload["validation"]
    data = add_dissipation_targets(prepare_joint(rows))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    norms = {k: v.to(device) for k, v in checkpoint["normalization"].items()}
    data = normalized_dino(data, norms["dino_mean"].cpu(), norms["dino_scale"].cpu())
    state = {k: v.to(device) for k, v in checkpoint["trajectory_state"].items()}
    model = ConsolidatedPhysicsDiffusion(
        data["condition"].shape[-1], data["dino_global"].shape[-1],
        data["point_dino"].shape[-1], data["token"].shape[1],
    ).to(device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    target_patch = patch_wrench_targets(data)
    _, abar = cosine_schedule(30, device)
    audit = full_reverse_audit(
        model, data, {"patch": target_patch}, state, norms,
        checkpoint["deformation_scale"].to(device), abar, args.batch, device,
    )
    report = {
        "experiment": "E16_consolidated_matched_validation_audit",
        "checkpoint": args.checkpoint, "audit": audit,
        "validation_episodes": len(rows), "oracle_inputs_at_inference": False,
        "posthoc_projection": False, "sealed_test_used": False,
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
