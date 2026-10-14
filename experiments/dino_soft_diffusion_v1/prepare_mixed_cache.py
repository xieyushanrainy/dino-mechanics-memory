#!/usr/bin/env python3
"""Build a compact mixed rigid/soft cache using the frozen C1 conditioner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs, targets_and_stages
from dino_mechanics_memory.training import seed_all
from experiments.rotation_rigid_prior_twopass_v1.probes.e15_mixture_head import build, to_device


def fixed_points(mask: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    active = mask.nonzero().flatten()
    if not len(active):
        raise ValueError("episode has no persistent observed points")
    if len(active) >= count:
        selected = active[torch.linspace(0, len(active) - 1, count).round().long()]
        valid = torch.ones(count, dtype=torch.bool)
    else:
        padding = active[-1:].expand(count - len(active))
        selected = torch.cat((active, padding))
        valid = torch.arange(count) < len(active)
    return selected, valid


@torch.no_grad()
def prepare(pool, trunk, device, points: int, label: str, limit: int) -> list[dict]:
    rows = []
    total = min(limit, len(pool)) if limit else len(pool)
    for index in range(total):
        sample = pool[index]
        batch = to_device(sample, device)
        targets, _ = targets_and_stages(batch)
        valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
        if int(valid.sum()) < 4:
            continue
        output = trunk(**model_inputs(batch))
        hidden_mask = batch["input_mask"][:, None, :, None].to(output.physical_hidden.dtype)
        condition = (output.physical_hidden * hidden_mask).sum((1, 2))
        condition = condition / hidden_mask.sum((1, 2)).clamp_min(1)

        dino_mask = batch["input_mask"][0] & batch["dino_valid"][0]
        dino = batch["dino"][0].float()
        if dino_mask.any():
            dino_mean = dino[dino_mask].mean(0)
            dino_maximum = dino[dino_mask].amax(0)
        else:
            dino_mean = torch.zeros(dino.shape[-1], device=device)
            dino_maximum = torch.zeros_like(dino_mean)
        dino_global = torch.cat((dino_mean, dino_maximum))

        selected, point_valid = fixed_points(sample["input_mask"], points)
        selected_device = selected.to(device)
        radius = targets.radius[0].clamp_min(1e-6)
        reference = targets.reference_shape[0, selected_device]
        deformation = targets.displacement[0, :, selected_device] / radius
        target_point_valid = batch["target_mask"][0, :, selected_device]

        floor_z = batch["floor_z"][0]
        target_minimum = batch["target"][0, ..., 2].masked_fill(
            ~batch["target_mask"][0], torch.inf,
        ).amin(-1)
        contact = target_minimum <= floor_z + 0.02 * radius
        previous = torch.cat((targets.com[0, :1], targets.com[0, :-1]), 0)
        speed = torch.linalg.vector_norm(targets.com[0] - previous, dim=-1) / radius
        rest = contact & (speed <= 0.01) & valid
        if len(rest) >= 3:
            persistent = rest.clone(); persistent[:2] = False
            persistent[2:] &= rest[1:-1] & rest[:-2]
            rest = persistent

        observed_com = (batch["x1"][0] * batch["input_mask"][0, :, None]).sum(0)
        observed_com = observed_com / batch["input_mask"][0].sum().clamp_min(1)
        boundary_point = torch.zeros(6, 3)
        boundary_normal = torch.zeros(6, 3); boundary_normal[0, 2] = 1
        boundary_mask = torch.zeros(6, dtype=torch.bool); boundary_mask[0] = True
        rows.append({
            "condition": condition[0].cpu(),
            "dino_global": dino_global.cpu(),
            "rotation": targets.rotation[0].cpu(),
            "com": targets.com[0].cpu(),
            "observed_rotation": torch.eye(3),
            "observed_com": observed_com.cpu(),
            "radius": radius.cpu(),
            "prior_rotation": output.rotation[0].cpu(),
            "prior_com": output.com[0].cpu(),
            "valid": valid.cpu(),
            "physics_reference": targets.reference_shape[0, selected_device].cpu(),
            "physics_boundary_point": boundary_point,
            "physics_boundary_normal": boundary_normal,
            "physics_boundary_mask": boundary_mask,
            "physics_contact": contact.cpu(),
            "physics_rest": rest.cpu(),
            "point_reference": (reference / radius).half().cpu(),
            "point_dino": batch["dino"][0, selected_device].half().cpu(),
            "point_valid": point_valid & sample["dino_valid"][selected],
            "target_point_valid": target_point_valid.cpu(),
            "deformation": deformation.half().cpu(),
            "family": sample["family"],
            "asset": sample["uid"],
            "scene": sample["episode_id"],
        })
        if (index + 1) % 25 == 0 or index + 1 == total:
            print(f"  {label}: {index + 1}/{total}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--manifest", default="data/manifests/deformation_pure_cohorts_v1_candidate.json")
    parser.add_argument("--config", default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--trunk", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--points", type=int, default=128)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=0)
    args = parser.parse_args(); seed_all(42); device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    train_pool = dataset(args.dataset, manifest, "train", families=("rigid", "soft_body"), seed=42)
    validation_pool = dataset(args.dataset, manifest, "validation", families=("rigid", "soft_body"), seed=42)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    trunk = build(config, device, 1, config.model.blocks, "kabsch")
    trunk.load_state_dict(torch.load(args.trunk, map_location=device, weights_only=False)["model"], strict=True)
    trunk.eval()
    for parameter in trunk.parameters():
        parameter.requires_grad_(False)
    train = prepare(train_pool, trunk, device, args.points, "train", args.train_limit)
    validation = prepare(
        validation_pool, trunk, device, args.points, "validation", args.validation_limit,
    )
    payload = {
        "train": train,
        "validation": validation,
        "frames": train[0]["rotation"].shape[0],
        "points": args.points,
        "manifest": args.manifest,
        "trunk": args.trunk,
        "sealed_test_used": False,
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"wrote {output}: {len(train)} train / {len(validation)} validation")


if __name__ == "__main__":
    main()
