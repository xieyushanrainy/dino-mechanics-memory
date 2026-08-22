#!/usr/bin/env python3
"""Validation-only expert and routing audit for the material-aware MVP."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs
from dino_mechanics_memory.material_routed_contact import load_material_routed_contact
from dino_mechanics_memory.model import reconstruct_positions
from train_causal_material_gate_mvp import selected_manifest


def main():
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "cohort-manifest", "config", "global-checkpoint",
                 "rigid-checkpoint", "soft-checkpoint", "gate-checkpoint", "gate-metrics", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(args.config.read_text()))
    metrics = json.loads(args.gate_metrics.read_text())
    thresholds = metrics["routing"]
    model, _ = load_material_routed_contact(
        config, args.global_checkpoint, args.rigid_checkpoint, args.soft_checkpoint,
        args.gate_checkpoint, thresholds["rigid_threshold"], thresholds["soft_threshold"], device,
    )
    manifest = selected_manifest(load_manifest(args.manifest), load_manifest(args.cohort_manifest))
    validation = dataset(args.dataset, manifest, "validation", families=("rigid", "soft_body"), seed=42)
    totals = defaultdict(lambda: defaultdict(float)); counts = defaultdict(int)
    routes = defaultdict(lambda: defaultdict(int))
    with torch.inference_mode():
        for sample in validation:
            batch = {k: (v[None].to(device) if torch.is_tensor(v) else [v]) for k, v in sample.items()}
            result = model(**model_inputs(batch))
            mask = batch["target_mask"]
            target_com = (batch["target"] * mask[..., None]).sum(2) / mask.sum(2, keepdim=True).clamp_min(1)
            radius = torch.linalg.vector_norm(batch["x1"] - batch["x1"].mean(1, keepdim=True), dim=-1).amax(1).clamp_min(1e-6)
            family, environment = sample["family"], sample["environment"]
            key = f"{family}/{environment}"; counts[key] += 1
            global_position = reconstruct_positions(
                result.global_output.com, result.global_output.rotation,
                (batch["x1"] - batch["x1"].mean(1, keepdim=True)),
                torch.zeros_like(result.global_output.canonical_displacement),
            )
            oracle = result.rigid_output if family == "rigid" else result.soft_output
            for name, com, position in (
                ("global", result.global_output.com, global_position),
                ("rigid_expert", result.rigid_output.com, result.rigid_output.position),
                ("soft_expert", result.soft_output.com, result.soft_output.position),
                ("oracle", oracle.com, oracle.position),
                ("routed", result.com, result.position),
            ):
                totals[key][f"{name}_com_error"] += float(
                    (torch.linalg.vector_norm(com-target_com, dim=-1)/radius[:, None]).mean()
                )
                point = torch.linalg.vector_norm(position-batch["target"], dim=-1)/radius[:, None, None]
                totals[key][f"{name}_point_error"] += float((point*mask).sum()/mask.sum().clamp_min(1))
            route_name = ("rigid", "soft", "abstain")[int(result.route)]
            routes[key][route_name] += 1
    report = {
        "contract": "material_routed_contact_mvp_validation_v1",
        "sealed_test_used": False,
        "thresholds": thresholds,
        "groups": {
            key: {"episodes": counts[key], "routes": dict(routes[key]),
                  **{name: value/counts[key] for name, value in values.items()}}
            for key, values in sorted(totals.items())
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
