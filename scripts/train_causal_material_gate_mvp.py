#!/usr/bin/env python3
"""Train a resumable pre-correction DINO-only material gate."""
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
from dino_mechanics_memory.data import dataset, load_manifest
from dino_mechanics_memory.material_routed_contact import (
    CausalDinoOnlyGate, DEDICATED_SOFT_ROOTS, causal_dino_features,
)
from dino_mechanics_memory.provenance import file_sha256
from dino_mechanics_memory.rigidity_gate import binary_metrics
from dino_mechanics_memory.staging import module_sha256
from dino_mechanics_memory.training import move, seed_all


def atomic_torch(value, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary); os.replace(temporary, path)


def atomic_json(value, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n"); os.replace(temporary, path)


def rollout_identity(sample: dict) -> str:
    """Stable rollout identity from the public dataset sample contract."""
    episode = sample.get("episode_id")
    if not isinstance(episode, str) or not episode:
        raise ValueError("material gate sample is missing episode_id")
    return episode.rsplit("__", 1)[-1]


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
def build_cache(args, manifest, protected, device):
    if args.cache.exists():
        value = torch.load(args.cache, map_location="cpu", weights_only=False)
        if value.get("contract") != "causal_dino_only_feature_cache_v3" or value.get("protected") != protected:
            raise ValueError("existing material cache does not match frozen inputs")
        return value
    splits = {}
    for split in ("train", "validation"):
        source = dataset(args.dataset, manifest, split, families=("rigid", "soft_body"), seed=args.seed)
        rows = []
        # Cache every retained force path. Static features should agree across
        # paths, and calibration must nevertheless audit the complete support.
        for uid in source.uids:
            for environment, indices in sorted(source.by_uid_environment[uid].items()):
                for index in indices:
                    batch = source[index]
                    rollout = rollout_identity(batch)
                    batch = {key: (value[None] if torch.is_tensor(value) else [value]) for key, value in batch.items()}
                    batch = move(batch, device)
                    dino = causal_dino_features(batch)
                    rows.append({
                        "uid": uid, "environment": environment, "rollout": rollout,
                        "target": float(batch["family"][0] == "soft_body"),
                        "dino": dino[0].cpu(),
                    })
        splits[split] = rows
    value = {"contract": "causal_dino_only_feature_cache_v3", "protected": protected, "splits": splits}
    args.cache.parent.mkdir(parents=True, exist_ok=True); atomic_torch(value, args.cache)
    return value


def tensors(rows, device):
    return (
        torch.stack([row["dino"] for row in rows]).to(device),
        torch.tensor([row["target"] for row in rows], device=device),
    )


def object_environment_rows(rows):
    """One equally weighted training example per UID/environment."""
    selected = {}
    for row in rows:
        selected.setdefault((row["uid"], row["environment"]), row)
    return [selected[key] for key in sorted(selected)]


def uid_aggregate(probability, target, rows):
    groups = {}
    for index, row in enumerate(rows): groups.setdefault(row["uid"], []).append(index)
    p, y, names = [], [], []
    for uid in sorted(groups):
        index = groups[uid]; p.append(probability[index].mean()); y.append(target[index[0]]); names.append(uid)
    return torch.stack(p), torch.stack(y), names


def conservative_abstention_thresholds(probability, target, margin=0.02):
    """Prefer abstention to ever sending ambiguous rigid paths to soft."""
    probability = probability.detach()
    rigid, soft = probability[~target.bool()], probability[target.bool()]
    low = min(float(torch.quantile(rigid, 0.95)), float(soft.min()) - margin)
    high = max(float(rigid.max()) + margin, float(torch.quantile(soft, 0.05)))
    low, high = max(0.0, low), min(1.0, high)
    if low >= high:
        midpoint = (low + high) / 2
        low, high = max(0.0, midpoint - margin / 2), min(1.0, midpoint + margin / 2)
    rigid_route = probability <= low; soft_route = probability >= high
    wrong_rigid_to_soft = int((soft_route & ~target.bool()).sum())
    wrong_soft_to_rigid = int((rigid_route & target.bool()).sum())
    return low, high, wrong_rigid_to_soft, wrong_soft_to_rigid, float((rigid_route | soft_route).float().mean())


def routing_breakdown(probability, target, rows, low, high):
    result = {}
    for p, y, row in zip(probability, target, rows):
        key = f'{"soft" if bool(y) else "rigid"}/{row["environment"]}'
        route = "rigid" if float(p) <= low else "soft" if float(p) >= high else "abstain"
        result.setdefault(key, {"rigid": 0, "soft": 0, "abstain": 0})[route] += 1
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "cohort-manifest", "config", "output", "cache"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    # Accepted only so an older launcher fails neither parsing nor provenance;
    # these downstream artifacts never enter the v2 gate or feature cache.
    for name in ("global-checkpoint", "rigid-checkpoint", "soft-checkpoint"):
        parser.add_argument(f"--{name}", type=Path, help=argparse.SUPPRESS)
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
    protected = {
        "manifest": file_sha256(args.manifest), "cohort_manifest": file_sha256(args.cohort_manifest),
        "config": file_sha256(args.config),
        "feature_contract": CausalDinoOnlyGate.contract_version,
    }
    cache = build_cache(args, selected, protected, device)
    train_rows = object_environment_rows(cache["splits"]["train"])
    train_dino, train_y = tensors(train_rows, device)
    valid_dino, valid_y = tensors(cache["splits"]["validation"], device)
    model = CausalDinoOnlyGate(train_dino.shape[-1]).to(device)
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
            loss=F.binary_cross_entropy_with_logits(model(train_dino[index]),train_y[index])
            optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad(): validation=float(F.binary_cross_entropy_with_logits(model(valid_dino),valid_y))
        history.append({"epoch":epoch,"train_bce":sum(losses)/len(losses),"validation_bce":validation})
        improved=validation<best-1e-6
        if improved: best,bad=validation,0
        else: bad+=1
        state={"contract":model.contract_version,"seed":args.seed,"epoch":epoch,"best":best,"bad_epochs":bad,
               "history":history,"protected":protected,"dimensions":{"dino":train_dino.shape[-1]},
               "model":model.state_dict(),"optimizer":optimizer.state_dict(),"status":"running","architecture_sha256":module_sha256(model)}
        atomic_torch(state,latest)
        if improved: atomic_torch(state,best_path)
        if bad>=args.patience: break
    state=torch.load(latest,map_location="cpu",weights_only=False); state["status"]="complete"; atomic_torch(state,latest)
    best_state=torch.load(best_path,map_location=device,weights_only=False); model.load_state_dict(best_state["model"]); model.eval()
    with torch.no_grad(): probability=model(valid_dino).sigmoid()
    uid_p,uid_y,uids=uid_aggregate(probability,valid_y,cache["splits"]["validation"])
    low,high,wrong_rigid,wrong_soft,coverage=conservative_abstention_thresholds(probability,valid_y)
    metrics={
        "contract":"causal_material_gate_mvp_metrics_v1","sealed_test_used":False,
        "best_epoch":best_state["epoch"],"best_validation_bce":best_state["best"],
        "episode":asdict(binary_metrics(probability,valid_y,0.5)),
        "uid":asdict(binary_metrics(uid_p,uid_y,0.5)),
        "routing":{"method":"all_rollouts_conservative_v2","margin":0.02,
                   "rigid_threshold":low,"soft_threshold":high,
                   "wrong_rigid_to_soft":wrong_rigid,"wrong_soft_to_rigid":wrong_soft,
                   "coverage":coverage,
                   "breakdown":routing_breakdown(probability,valid_y,cache["splits"]["validation"],low,high)},
        "per_uid":{uid:{"p_soft":float(p),"target":int(y)} for uid,p,y in zip(uids,uid_p,uid_y)},
    }
    atomic_json(metrics,output/"metrics.json"); print(json.dumps(metrics,indent=2))


if __name__ == "__main__": main()
