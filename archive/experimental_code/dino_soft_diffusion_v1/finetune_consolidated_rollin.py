#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""Continue only the generated-state roll-in phase of an E16 artifact."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule

from .consolidated_model import ConsolidatedPhysicsDiffusion
from .train_coupled_generation import add_dissipation_targets, normalize_contact
from .train_joint import prepare_joint
from .train_patch_wrench_generation import normalize_state, patch_wrench_targets
from .train_path import normalized_dino
from .train_consolidated import (
    balanced_indices, clean_state, encode_targets, full_reverse_audit,
    generated_losses, generated_state_rollin, save_checkpoint,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--path-weight", type=float, default=2.)
    parser.add_argument("--contact-weight", type=float, default=.5)
    parser.add_argument("--area-weight", type=float, default=.5)
    parser.add_argument("--rigid-weight", type=float, default=25.)
    parser.add_argument("--seed", type=int, default=27182)
    args = parser.parse_args(); seed_all(args.seed); device = torch.device(args.device)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = add_dissipation_targets(prepare_joint(payload["train"]))
    validation = add_dissipation_targets(prepare_joint(payload["validation"]))
    norms = {k: v.to(device) for k, v in source["normalization"].items()}
    for data in (train, validation):
        normalized_dino(data, norms["dino_mean"].cpu(), norms["dino_scale"].cpu())
    state = {k: v.to(device) for k, v in source["trajectory_state"].items()}
    scale = source["deformation_scale"].to(device)
    model = ConsolidatedPhysicsDiffusion(
        train["condition"].shape[-1], train["dino_global"].shape[-1],
        train["point_dino"].shape[-1], train["token"].shape[1],
    ).to(device)
    model.load_state_dict(source["model"]); model.train()
    for parameter in model.deformation.parameters(): parameter.requires_grad_(False)

    train_latent, train_contact = encode_targets(model, train, state, scale, args.batch, device)
    train_patch = patch_wrench_targets(train)
    # The continuation must use the source normalization, not recompute it.
    train_clean = clean_state(train, state, train_latent, train_contact, train_patch, norms)
    validation_patch = patch_wrench_targets(validation)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    _, abar = cosine_schedule(30, device)
    noise = torch.Generator(device=device).manual_seed(args.seed)
    indices = torch.Generator().manual_seed(args.seed)
    curve = []; started = time.time()
    for step in range(1, args.steps + 1):
        index = balanced_indices(train, args.batch, indices)
        batch = {k: v[index].to(device) for k, v in train.items()}
        target = train_clean[index].to(device)
        predicted, contact, patch = generated_state_rollin(
            model, target, batch, state, norms, abar, noise,
        )
        loss, _ = generated_losses(
            model, predicted, target, batch, state, norms, scale, contact, patch,
            args.contact_weight, args.area_weight, args.rigid_weight, args.path_weight,
        )
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.); optimizer.step()
        if step % 25 == 0 or step == args.steps:
            record = {"step": step, "loss": float(loss.detach()),
                      "elapsed_minutes": (time.time() - started) / 60}
            curve.append(record); print(json.dumps(record), flush=True)

    audit = full_reverse_audit(
        model, validation, {"patch": validation_patch}, state, norms, scale,
        abar, 8, device,
    )
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        output.with_suffix(".pt"), model, args, state, norms, scale,
        {"continuation": curve}, "path_emphasized_rollin", audit,
    )
    report = {
        "experiment": output.stem,
        "checkpoint": str(output.with_suffix(".pt")), "continuation_of": args.checkpoint,
        "audit": audit, "upstream_learned_dependencies": ["runs/plan_v3/seed_armA.pt"],
        "intermediate_checkpoint_dependencies_at_inference": [],
        "oracle_inputs_at_inference": False, "posthoc_projection": False,
        "sealed_test_used": False, "elapsed_minutes": (time.time() - started) / 60,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
