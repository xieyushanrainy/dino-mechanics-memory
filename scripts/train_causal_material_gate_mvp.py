#!/usr/bin/env python3
"""Train a resumable pre-correction DINO+geometry material gate."""
from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs
from dino_mechanics_memory.material_routed_contact import (
    CausalDinoGeometryGate, DEDICATED_SOFT_ROOTS, causal_material_features,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.provenance import file_sha256
from dino_mechanics_memory.rigidity_gate import binary_metrics
from dino_mechanics_memory.staging import freeze, module_sha256
from dino_mechanics_memory.training import build_shared_modules, load_v5_stage, move, seed_all


def atomic_torch(value, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary); os.replace(temporary, path)


def atomic_json(value, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n"); os.replace(temporary, path)


def selected_manifest(manifest, cohort_manifest):
    value = copy.deepcopy(manifest)
    for split in ("train", "validation", "test"):
        selected = {row["uid"] for row in cohort_manifest["splits"][split]}
        rows = []
        for row in value["splits"][split]:
            if row["uid"] not in selected:
                continue
            if row["cohort"] == "soft_inclusive" and not (
                {source["source_root"] for source in row["environments"].values()}
                <= DEDICATED_SOFT_ROOTS
            ):
                continue
            rows.append(row)
        value["splits"][split] = rows
    return value


@torch.no_grad()
def build_cache(args, manifest, config, physical, protected, device):
    if args.cache.exists():
        value = torch.load(args.cache, map_location="cpu", weights_only=False)
        if value.get("contract") != "causal_material_feature_cache_mvp_v1" or value.get("protected") != protected:
            raise ValueError("existing material cache does not match frozen inputs")
        return value
    splits = {}
    for split in ("train", "validation"):
        source = dataset(args.dataset, manifest, split, families=("rigid", "soft_body"), seed=args.seed)
        rows = []
        # Material is object-level: cache rollout zero once per UID/environment.
        for uid in source.uids:
            for environment, indices in sorted(source.by_uid_environment[uid].items()):
                batch = source[indices[0]]
                batch = {key: (value[None] if torch.is_tensor(value) else [value]) for key, value in batch.items()}
                batch = move(batch, device)
                global_output = physical(**model_inputs(batch))
                shape, _, radius = centered_reference(batch["x1"], batch["input_mask"])
                dino, geometry = causal_material_features(batch, global_output, shape, radius)
                rows.append({
                    "uid": uid, "environment": environment,
                    "target": float(batch["family"][0] == "soft_body"),
                    "dino": dino[0].cpu(), "geometry": geometry[0].cpu(),
                })
        splits[split] = rows
    value = {"contract": "causal_material_feature_cache_mvp_v1", "protected": protected, "splits": splits}
    args.cache.parent.mkdir(parents=True, exist_ok=True); atomic_torch(value, args.cache)
    return value


def tensors(rows, device):
    return (
        torch.stack([row["dino"] for row in rows]).to(device),
        torch.stack([row["geometry"] for row in rows]).to(device),
        torch.tensor([row["target"] for row in rows], device=device),
    )


def uid_aggregate(probability, target, rows):
    groups = {}
    for index, row in enumerate(rows): groups.setdefault(row["uid"], []).append(index)
    p, y, names = [], [], []
    for uid in sorted(groups):
        index = groups[uid]; p.append(probability[index].mean()); y.append(target[index[0]]); names.append(uid)
    return torch.stack(p), torch.stack(y), names


def abstention_thresholds(probability, target):
    values = sorted({0.0, 1.0, *map(float, probability.detach().cpu())})
    best = None
    for low in values:
        for high in values:
            if low >= high: continue
            rigid = probability <= low; soft = probability >= high
            wrong = int((rigid & target.bool()).sum() + (soft & ~target.bool()).sum())
            coverage = float((rigid | soft).float().mean())
            score = (-wrong, coverage, high - low)
            if best is None or score > best[0]: best = (score, low, high)
    return best[1], best[2], -best[0][0], best[0][1]


def main():
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "cohort-manifest", "config", "global-checkpoint", "rigid-checkpoint", "soft-checkpoint", "output", "cache"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42); parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=100); parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64); parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args(); seed_all(args.seed); device = torch.device(args.device)
    manifest = load_manifest(args.manifest); cohort = load_manifest(args.cohort_manifest)
    selected = selected_manifest(manifest, cohort)
    expected = {"train": 122, "validation": 26, "test": 24}
    actual = {split: len(selected["splits"][split]) for split in expected}
    if actual != expected: raise ValueError(f"material gate UID contract mismatch: {actual} != {expected}")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device); freeze(physical); physical.eval()
    protected = {
        "manifest": file_sha256(args.manifest), "cohort_manifest": file_sha256(args.cohort_manifest),
        "config": file_sha256(args.config), "global": file_sha256(args.global_checkpoint),
        "rigid": file_sha256(args.rigid_checkpoint), "soft": file_sha256(args.soft_checkpoint),
    }
    cache = build_cache(args, selected, config, physical, protected, device)
    train_dino, train_geometry, train_y = tensors(cache["splits"]["train"], device)
    valid_dino, valid_geometry, valid_y = tensors(cache["splits"]["validation"], device)
    model = CausalDinoGeometryGate(train_dino.shape[-1], train_geometry.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    latest, best_path = output/"latest.pt", output/"best.pt"
    start, best, bad, history = 1, float("inf"), 0, []
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        if state.get("protected") != protected or state.get("seed") != args.seed:
            raise ValueError("material gate resume contract mismatch")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start, best, bad, history = state["epoch"]+1, state["best"], state["bad_epochs"], state["history"]
        if state.get("status") == "complete": start = args.epochs + 1
    # The selected cache is exactly balanced by UID and environment.
    for epoch in range(start, args.epochs+1):
        generator = torch.Generator(device=device).manual_seed(args.seed+epoch)
        order = torch.randperm(len(train_y), generator=generator, device=device)
        model.train(); losses=[]
        for offset in range(0,len(order),args.batch_size):
            index=order[offset:offset+args.batch_size]
            loss=F.binary_cross_entropy_with_logits(model(train_dino[index],train_geometry[index]),train_y[index])
            optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad(): validation=float(F.binary_cross_entropy_with_logits(model(valid_dino,valid_geometry),valid_y))
        history.append({"epoch":epoch,"train_bce":sum(losses)/len(losses),"validation_bce":validation})
        improved=validation<best-1e-6
        if improved: best,bad=validation,0
        else: bad+=1
        state={"contract":model.contract_version,"seed":args.seed,"epoch":epoch,"best":best,"bad_epochs":bad,
               "history":history,"protected":protected,"dimensions":{"dino":train_dino.shape[-1],"geometry":train_geometry.shape[-1]},
               "model":model.state_dict(),"optimizer":optimizer.state_dict(),"status":"running","architecture_sha256":module_sha256(model)}
        atomic_torch(state,latest)
        if improved: atomic_torch(state,best_path)
        if bad>=args.patience: break
    state=torch.load(latest,map_location="cpu",weights_only=False); state["status"]="complete"; atomic_torch(state,latest)
    best_state=torch.load(best_path,map_location=device,weights_only=False); model.load_state_dict(best_state["model"]); model.eval()
    with torch.no_grad(): probability=model(valid_dino,valid_geometry).sigmoid()
    uid_p,uid_y,uids=uid_aggregate(probability,valid_y,cache["splits"]["validation"])
    low,high,wrong,coverage=abstention_thresholds(uid_p,uid_y)
    metrics={
        "contract":"causal_material_gate_mvp_metrics_v1","sealed_test_used":False,
        "best_epoch":best_state["epoch"],"best_validation_bce":best_state["best"],
        "episode":asdict(binary_metrics(probability,valid_y,0.5)),
        "uid":asdict(binary_metrics(uid_p,uid_y,0.5)),
        "routing":{"rigid_threshold":low,"soft_threshold":high,"wrong_routes":wrong,"coverage":coverage},
        "per_uid":{uid:{"p_soft":float(p),"target":int(y)} for uid,p,y in zip(uids,uid_p,uid_y)},
    }
    atomic_json(metrics,output/"metrics.json"); print(json.dumps(metrics,indent=2))


if __name__ == "__main__": main()
