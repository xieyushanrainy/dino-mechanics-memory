#!/usr/bin/env python3
"""Cache frozen features, then train resumable rigidity-gate ablations."""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import load_manifest, model_inputs
from dino_mechanics_memory.rigidity_gate import (
    GATE_ARMS, RigidityGate, binary_metrics, calibrate_threshold,
    masked_mean_std,
)
from dino_mechanics_memory.provenance import file_sha256
from dino_mechanics_memory.staging import freeze, module_sha256
from dino_mechanics_memory.training import (
    build_interaction_module, load_selected_rigid_path, load_v5_stage, move,
)
from dino_mechanics_memory.data import dataset


def atomic_torch(value, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json(value, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_config(path: Path) -> V5Config:
    return V5Config.from_dict(json.loads(path.read_text()))


@torch.no_grad()
def episode_features(batch, rigid_path, interaction):
    output = rigid_path(**model_inputs(batch))
    interaction_output = interaction(
        output.reference_shape, output.position, batch["input_mask"],
        batch["floor_z"], output.physical_hidden,
        batch.get("boundary_point"), batch.get("boundary_normal"),
        batch.get("boundary_mask"),
    )
    point_mask = batch["input_mask"]
    dino_mask = point_mask & batch["dino_valid"]
    dino = masked_mean_std(batch["dino"], dino_mask, (1,))
    physical_mask = point_mask[:, None].expand(-1, output.physical_hidden.shape[1], -1)
    physical = masked_mean_std(output.physical_hidden, physical_mask, (1, 2))
    centred = output.reference_shape / output.radius[:, None, None]
    valid = point_mask[..., None]
    lower = centred.masked_fill(~valid, torch.inf).amin(1)
    upper = centred.masked_fill(~valid, -torch.inf).amax(1)
    geometry = torch.cat((physical, lower, upper, output.radius[:, None]), -1)
    latent = masked_mean_std(interaction_output.latent, physical_mask, (1, 2))
    contact = interaction_output.contact_logits.sigmoid().masked_fill(~physical_mask, 0)
    contact_mean = contact.sum((1, 2)) / physical_mask.sum((1, 2)).clamp_min(1)
    contact_max = contact.masked_fill(~physical_mask, -torch.inf).amax((1, 2))
    event = interaction_output.event_time
    summaries = torch.stack((contact_mean, contact_max, event.mean(1), event.amin(1), event.amax(1)), -1)
    return {"dino": dino.cpu(), "geometry": geometry.cpu(), "interaction": torch.cat((latent, summaries), -1).cpu()}


def build_cache(args, manifest, config, device, protected):
    if args.cache.exists():
        value = torch.load(args.cache, map_location="cpu", weights_only=False)
        if value.get("contract") != "v5_rigidity_gate_feature_cache_v1" or value.get("protected") != protected:
            raise ValueError("existing gate feature cache does not match frozen inputs")
        return value
    rigid_path, _ = load_selected_rigid_path(
        config, args.global_checkpoint, args.linear_checkpoint,
        args.angular_checkpoint, device,
    )
    interaction = build_interaction_module(config, device)
    interaction_state = load_v5_stage(
        interaction, args.interaction_checkpoint, "shared_interaction", device,
    )
    if interaction_state.get("protected", {}).get("selected_rigid_path") != module_sha256(rigid_path):
        raise ValueError(
            "interaction checkpoint does not protect the selected corrected rigid path"
        )
    freeze(interaction); rigid_path.eval(); interaction.eval()
    splits = {}
    for split in ("train", "validation"):
        source = dataset(args.dataset, manifest, split, families=("rigid", "soft_body"), seed=args.seed)
        rows = []
        for batch in DataLoader(source, batch_size=1, shuffle=False):
            batch = move(batch, device)
            features = episode_features(batch, rigid_path, interaction)
            rows.append({
                "uid": batch["uid"][0], "episode_id": batch["episode_id"][0],
                "target": float(batch["family"][0] == "soft_body"),
                **{name: value[0] for name, value in features.items()},
            })
        splits[split] = rows
    value = {"contract": "v5_rigidity_gate_feature_cache_v1", "protected": protected, "splits": splits}
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch(value, args.cache)
    return value


def tensors(rows, device):
    return (
        {name: torch.stack([row[name] for row in rows]).to(device) for name in ("dino", "geometry", "interaction")},
        torch.tensor([row["target"] for row in rows], device=device),
    )


def uid_aggregate(probability, target, rows):
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["uid"], []).append(index)
    probs, labels, uids = [], [], []
    for uid in sorted(groups):
        index = groups[uid]
        probs.append(probability[index].mean())
        labels.append(target[index[0]])
        uids.append(uid)
    return torch.stack(probs), torch.stack(labels), uids


def uid_weights(rows, device):
    counts = {}
    for row in rows:
        counts[row["uid"]] = counts.get(row["uid"], 0) + 1
    values = torch.tensor([1 / counts[row["uid"]] for row in rows], device=device)
    return values / values.mean()


def report(probability, target, rows):
    uid_probability, uid_target, uids = uid_aggregate(probability, target, rows)
    threshold, feasible = calibrate_threshold(uid_probability, uid_target)
    episode = asdict(binary_metrics(probability, target, threshold))
    uid = asdict(binary_metrics(uid_probability, uid_target, threshold))
    per_uid = {name: {"p_soft": float(p), "target": int(y)} for name, p, y in zip(uids, uid_probability, uid_target)}
    return {"threshold": threshold, "constraints_feasible": feasible, "episode": episode, "uid": uid, "per_uid": per_uid}


def train_arm(args, arm, cache, device, protected):
    output = args.output / arm
    output.mkdir(parents=True, exist_ok=True)
    train_x, train_y = tensors(cache["splits"]["train"], device)
    valid_x, valid_y = tensors(cache["splits"]["validation"], device)
    train_weight = uid_weights(cache["splits"]["train"], device)
    valid_weight = uid_weights(cache["splits"]["validation"], device)
    if arm == "constant":
        probability = torch.full_like(valid_y, .5)
        result = report(probability, valid_y, cache["splits"]["validation"])
        result.update({"arm": arm, "contract": "v5_rigidity_gate_constant_baseline_v1"})
        atomic_json(result, output / "metrics.json")
        return result
    dimensions = {name: value.shape[-1] for name, value in train_x.items()}
    model = RigidityGate(**{f"{name}_dim": width for name, width in dimensions.items()}, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    latest = output / "latest.pt"; best_path = output / "best.pt"
    start, best, bad, history = 1, float("inf"), 0, []
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        expected = {"arm": arm, "seed": args.seed, "protected": protected, "dimensions": dimensions}
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError(f"resume contract mismatch for gate arm {arm}")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start, best, bad, history = state["epoch"] + 1, state["best"], state["bad_epochs"], state["history"]
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda" and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"], device)
        if state.get("status") == "complete": start = args.epochs + 1
    for epoch in range(start, args.epochs + 1):
        # Epoch-addressable ordering makes a resumed run identical to an
        # uninterrupted run at the next epoch boundary.
        generator = torch.Generator(device=device).manual_seed(args.seed + epoch)
        model.train(); order = torch.randperm(len(train_y), generator=generator, device=device)
        losses = []
        for offset in range(0, len(order), args.batch_size):
            index = order[offset:offset + args.batch_size]
            raw = F.binary_cross_entropy_with_logits(
                model({k: v[index] for k, v in train_x.items()}, arm),
                train_y[index], reduction="none",
            )
            loss = (raw * train_weight[index]).sum() / train_weight[index].sum()
            optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(float(loss))
        model.eval()
        with torch.no_grad():
            raw_validation = F.binary_cross_entropy_with_logits(
                model(valid_x, arm), valid_y, reduction="none",
            )
            validation_loss = float(
                (raw_validation * valid_weight).sum() / valid_weight.sum()
            )
        history.append({"epoch": epoch, "train_bce": sum(losses) / len(losses), "validation_bce": validation_loss})
        improved = validation_loss < best - 1e-6
        if improved: best, bad = validation_loss, 0
        else: bad += 1
        state = {"contract": RigidityGate.contract_version, "arm": arm, "seed": args.seed, "epoch": epoch,
                 "best": best, "bad_epochs": bad, "history": history, "dimensions": dimensions,
                 "protected": protected, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "status": "running", "architecture_sha256": module_sha256(model),
                 "torch_rng_state": torch.get_rng_state(),
                 "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        atomic_torch(state, latest)
        if improved: atomic_torch(state, best_path)
        if bad >= args.patience: break
    state = torch.load(latest, map_location=device, weights_only=False)
    state["status"] = "complete"; atomic_torch(state, latest)
    best_state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"]); model.eval()
    with torch.no_grad(): probability = model(valid_x, arm).sigmoid()
    result = report(probability, valid_y, cache["splits"]["validation"])
    result.update({"arm": arm, "best_validation_bce": best_state["best"], "best_epoch": best_state["epoch"],
                   "checkpoint": str(best_path), "contract": RigidityGate.contract_version})
    atomic_json(result, output / "metrics.json")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True); parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True); parser.add_argument("--global-checkpoint", type=Path, required=True)
    parser.add_argument("--linear-checkpoint", type=Path, required=True); parser.add_argument("--angular-checkpoint", type=Path, required=True)
    parser.add_argument("--interaction-checkpoint", type=Path, required=True); parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42); parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15); parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4); parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=.1); parser.add_argument("--arms", nargs="+", choices=GATE_ARMS, default=list(GATE_ARMS))
    args = parser.parse_args(); seed_all(args.seed); args.output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest); config = load_config(args.config); device = torch.device(args.device)
    protected = {"manifest": file_sha256(args.manifest), "config": file_sha256(args.config),
                 "global": file_sha256(args.global_checkpoint), "linear": file_sha256(args.linear_checkpoint),
                 "angular": file_sha256(args.angular_checkpoint), "interaction": file_sha256(args.interaction_checkpoint)}
    cache = build_cache(args, manifest, config, device, protected)
    results = {arm: train_arm(args, arm, cache, device, protected) for arm in args.arms}
    summary = {"contract": "v5_rigidity_gate_experiment_v1", "seed": args.seed, "sealed_test_used": False,
               "feature_cache": str(args.cache), "protected": protected, "arms": results}
    atomic_json(summary, args.output / "summary.json")
    print(json.dumps({arm: value["uid"] for arm, value in results.items()}, indent=2))


if __name__ == "__main__": main()
