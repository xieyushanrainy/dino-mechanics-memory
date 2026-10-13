#!/usr/bin/env python3
"""Prepare the complete non-test rigid v3 population for both diffusion arms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.training import seed_all
from experiments.rotation_rigid_prior_twopass_v1.probes.e15_mixture_head import build, to_device


@torch.no_grad()
def prepare(pool, trunk, device, label, limit=0):
    rows = []
    count = min(limit, len(pool)) if limit else len(pool)
    for index in range(count):
        sample = pool[index]
        batch = to_device(sample, device)
        targets, _ = targets_and_stages(batch)
        valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
        if int(valid.sum()) < 4:
            continue
        output = trunk(**model_inputs(batch))
        mask = batch["input_mask"][:, None, :, None].to(output.physical_hidden.dtype)
        condition = (output.physical_hidden * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
        # Canonical targets and trunk outputs are relative to x1.
        observed_rotation = torch.eye(3, device=device)
        observed_com = (batch["x1"][0] * batch["input_mask"][0, :, None]).sum(0)
        observed_com = observed_com / batch["input_mask"][0].sum().clamp_min(1)
        rows.append({
            "condition": condition[0].cpu(), "rotation": targets.rotation[0].cpu(),
            "com": targets.com[0].cpu(), "observed_rotation": observed_rotation.cpu(),
            "observed_com": observed_com.cpu(), "radius": targets.radius[0].cpu(),
            "prior_rotation": output.rotation[0].cpu(), "prior_com": output.com[0].cpu(),
            "valid": valid.cpu(), "asset": sample["uid"], "scene": sample["episode_id"],
        })
        if len(rows) % 100 == 0:
            print(f"    {label} {len(rows)}/{count}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--config", default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--trunk", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", default="runs/diffusion_rigid_trace_v1/realistic_full_cache.pt")
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--validation-episodes", type=int, default=0)
    args = parser.parse_args()
    seed_all(42)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    # The v3 manifest expands train with every remaining audited rigid UID while
    # preserving the original validation and sealed-test identities.
    train_pool = dataset(args.dataset, manifest, "train", families=("rigid",), seed=42)
    validation_pool = dataset(args.dataset, manifest, "validation", families=("rigid",), seed=42)
    view = manifest.get("views", {}).get("rigid_corrector")
    if view is None:
        view = {
            split: [row["uid"] for row in manifest["splits"][split]]
            for split in ("train", "validation", "test")
        }
    test_uids = set(view["test"])
    used_uids = set(view["train"]) | set(view["validation"])
    if test_uids & used_uids:
        raise RuntimeError("sealed-test UID leakage")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    trunk = build(config, device, 1, config.model.blocks, "kabsch")
    trunk.load_state_dict(torch.load(args.trunk, map_location=device, weights_only=False)["model"], strict=True)
    trunk.eval()
    for parameter in trunk.parameters():
        parameter.requires_grad_(False)
    train = prepare(train_pool, trunk, device, "train", args.episodes)
    validation = prepare(validation_pool, trunk, device, "validation", args.validation_episodes)
    payload = {
        "train": train, "validation": validation, "frames": train[0]["rotation"].shape[0],
        "train_assets": len(view["train"]),
        "validation_assets": len(view["validation"]),
        "sealed_test_used": False, "sealed_test_uids": len(test_uids),
        "manifest": args.manifest,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"  wrote {output}: {len(train)} train / {len(validation)} validation; "
          f"{len(test_uids)} sealed UIDs untouched")


if __name__ == "__main__":
    main()
