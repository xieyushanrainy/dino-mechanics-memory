#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E0: quantify what DINO says about material-dependent trajectory dynamics."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dino_mechanics_memory.data import dataset, load_manifest
from dino_mechanics_memory.canonical_geometry import canonical_targets


def descriptor(sample: dict) -> torch.Tensor:
    valid = sample["input_mask"] & sample["dino_valid"]
    if not valid.any():
        return torch.zeros(sample["dino"].shape[-1])
    return torch.nn.functional.normalize(sample["dino"][valid].float().mean(0), dim=0)


@torch.no_grad()
def dynamics(sample: dict) -> dict[str, float]:
    target = canonical_targets(
        sample["x1"][None], sample["target"][None], sample["input_mask"][None],
        sample["target_mask"][None],
    )
    radius = target.radius[0].clamp_min(1e-6)
    valid = sample["target_mask"].any(-1) & target.valid_rotation[0]
    displacement = target.displacement[0]
    mask = sample["target_mask"].float()
    rms = torch.sqrt(
        (displacement.square().sum(-1) * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    ) / radius

    points = sample["target"]
    floor_gap = points[..., 2].masked_fill(~sample["target_mask"], torch.inf).amin(-1)
    contact = (floor_gap <= 0.02 * radius) & valid
    com_z = target.com[0, :, 2] / radius
    contact_indices = contact.nonzero().flatten()
    if len(contact_indices):
        onset = int(contact_indices[0])
        tail = com_z[onset:]
        # Maximum rise above an earlier post-impact low point.  This measures
        # secondary lift-off without assuming one exact contact frame.
        running_low = torch.cummin(tail, dim=0).values
        rebound = float((tail - running_low).amax())
    else:
        rebound = 0.0

    previous = torch.cat((target.com[0, :1], target.com[0, :-1]), 0)
    speed = torch.linalg.vector_norm(target.com[0] - previous, dim=-1) / radius
    late = valid & (torch.arange(len(valid)) >= (3 * len(valid) // 4))
    late_speed = float(speed[late].mean()) if late.any() else 0.0
    return {
        "deformation": float(rms[valid].amax()) if valid.any() else 0.0,
        "rebound": rebound,
        "late_speed": late_speed,
    }


def collect(root: str, manifest: dict, split: str) -> list[dict]:
    source = dataset(root, manifest, split, families=("rigid", "soft_body"), seed=42)
    by_uid: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(source.rows):
        by_uid[row["uid"]].append(index)
    rows = []
    for count, uid in enumerate(sorted(by_uid), 1):
        episode_metrics = []
        first = None
        for index in by_uid[uid]:
            sample = source[index]
            first = sample if first is None else first
            episode_metrics.append(dynamics(sample))
        assert first is not None
        rows.append({
            "uid": uid,
            "family": first["family"],
            "descriptor": descriptor(first),
            **{
                key: float(torch.tensor([value[key] for value in episode_metrics]).median())
                for key in ("deformation", "rebound", "late_speed")
            },
        })
        print(f"  {split}: {count}/{len(by_uid)} {uid}", flush=True)
    return rows


def standardize(train: torch.Tensor, validation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = train.mean(0, keepdim=True)
    scale = train.std(0, keepdim=True).clamp_min(1e-5)
    return (train - mean) / scale, (validation - mean) / scale


def fit_probe(train: list[dict], validation: list[dict]) -> dict:
    train_x = torch.stack([row["descriptor"] for row in train])
    validation_x = torch.stack([row["descriptor"] for row in validation])
    train_x, validation_x = standardize(train_x, validation_x)
    train_y = torch.tensor([row["family"] == "soft_body" for row in train]).float()
    validation_y = torch.tensor([row["family"] == "soft_body" for row in validation]).float()
    layer = torch.nn.Linear(train_x.shape[-1], 1)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=2e-2, weight_decay=5e-2)
    for _ in range(500):
        logit = layer(train_x).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, train_y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    with torch.no_grad():
        probability = layer(validation_x).squeeze(-1).sigmoid()
        accuracy = ((probability >= 0.5) == validation_y.bool()).float().mean()
    result = {"cohort_accuracy": float(accuracy), "cohort_probabilities": {
        row["uid"]: float(value) for row, value in zip(validation, probability)
    }}

    # Ridge probes answer the harder question: does DINO distinguish degrees of
    # soft dynamics after cohort separation?  Fit only pure-soft UIDs.
    train_soft = torch.tensor([row["family"] == "soft_body" for row in train])
    validation_soft = torch.tensor([row["family"] == "soft_body" for row in validation])
    x = train_x[train_soft]
    xv = validation_x[validation_soft]
    eye = torch.eye(x.shape[-1])
    for key in ("deformation", "rebound", "late_speed"):
        y = torch.tensor([row[key] for row in train])[train_soft]
        yv = torch.tensor([row[key] for row in validation])[validation_soft]
        centre = y.mean(); scale = y.std().clamp_min(1e-6)
        weight = torch.linalg.solve(x.T @ x + 10.0 * eye, x.T @ ((y - centre) / scale))
        prediction = xv @ weight * scale + centre
        baseline = (yv - y.mean()).abs().mean()
        result[f"soft_{key}_mae"] = float((prediction - yv).abs().mean())
        result[f"soft_{key}_mean_baseline_mae"] = float(baseline)
        result[f"soft_{key}_mae_improvement"] = float(
            (baseline - (prediction - yv).abs().mean()) / baseline.clamp_min(1e-8)
        )
    return result


def summarize(rows: list[dict]) -> dict:
    result = {}
    for family in ("rigid", "soft_body"):
        selected = [row for row in rows if row["family"] == family]
        result[family] = {
            key: {
                "mean": float(torch.tensor([row[key] for row in selected]).mean()),
                "median": float(torch.tensor([row[key] for row in selected]).median()),
                "max": float(torch.tensor([row[key] for row in selected]).max()),
            }
            for key in ("deformation", "rebound", "late_speed")
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--manifest", default="data/manifests/deformation_pure_cohorts_v1_candidate.json")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E0_dino_dynamics_audit.json")
    args = parser.parse_args()
    torch.manual_seed(42)
    manifest = load_manifest(args.manifest)
    train = collect(args.dataset, manifest, "train")
    validation = collect(args.dataset, manifest, "validation")
    payload = {
        "experiment": "E0_dino_dynamics_audit",
        "manifest": args.manifest,
        "model_inputs": "DINO only; family labels are audit targets only",
        "sealed_test_used": False,
        "counts": {"train_uids": len(train), "validation_uids": len(validation)},
        "train_summary": summarize(train),
        "validation_summary": summarize(validation),
        "probe": fit_probe(train, validation),
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
