#!/usr/bin/env python3
"""Evaluate selected PhysTrace trajectory accuracy on validation and sealed test.

The script loads the frozen selected pipeline once, evaluates every retained
rollout, aggregates rollout errors within UID, and only then summarises across
UIDs. Test access requires an explicit acknowledgement flag.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dino_mechanics_memory.config import V5Config  # noqa: E402
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs  # noqa: E402
from dino_mechanics_memory.floor_boundary_graph import floor_as_boundary  # noqa: E402
from dino_mechanics_memory.losses import (  # noqa: E402
    causal_com_floor_multibounce_envelope,
    multi_bounce_envelope_phase_clock,
)
from dino_mechanics_memory.model import reconstruct_positions  # noqa: E402
from dino_mechanics_memory.soft_contact_corrector import (  # noqa: E402
    project_soft_nonpenetration,
)
import export_material_routed_deformation_trajectory as exporter  # noqa: E402


ARTIFACTS = {
    "manifest": ROOT / "data/manifests/rigid_multiboundary_v2.json",
    "bank_manifest": ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json",
    "config": ROOT / "config/deformation_stage1_v1.json",
    "checkpoint": ROOT / "runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt",
    "global_checkpoint": ROOT / "runs/official_rigid_multiboundary_v2/global/seed42/best.pt",
    "rigid_checkpoint": ROOT / "runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt",
    "gate_checkpoint": ROOT / "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt",
    "gate_metrics": ROOT / "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/metrics.json",
    "bank": ROOT / "runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt",
}
DATASET_ROOT = ROOT / "new_datasets"
DEFAULT_OUTPUT = ROOT / "runs/evaluation_held_out_trajectory_accuracy_v1"
HORIZONS = {
    "early_2_20": slice(0, 19),
    "middle_21_40": slice(19, 39),
    "late_41_60": slice(39, 59),
    "full_2_60": slice(0, 59),
}
METRICS = tuple(
    f"{quantity}_{horizon}"
    for quantity in ("point", "com")
    for horizon in HORIZONS
)
BOUNDARY_KEYS = (
    "boundary_point",
    "boundary_normal",
    "boundary_velocity",
    "boundary_mask",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_args(device: str) -> SimpleNamespace:
    return SimpleNamespace(device=device, **ARTIFACTS)


def collate_with_boundary_padding(samples: list[dict]) -> dict:
    """Pad inactive plane slots so floor and box cases can share a batch."""
    maximum = max(int(sample["boundary_mask"].shape[0]) for sample in samples)
    padded = []
    for sample in samples:
        current = int(sample["boundary_mask"].shape[0])
        if current == maximum:
            padded.append(sample)
            continue
        item = dict(sample)
        missing = maximum - current
        for key in BOUNDARY_KEYS:
            value = item[key]
            shape = (missing, *value.shape[1:])
            item[key] = torch.cat((value, torch.zeros(shape, dtype=value.dtype)), dim=0)
        padded.append(item)
    return default_collate(padded)


def load_pipeline(device: str):
    args = model_args(device)
    config = V5Config.from_dict(json.loads(ARTIFACTS["config"].read_text()))
    manifest = load_manifest(ARTIFACTS["manifest"])
    bank_manifest = load_manifest(ARTIFACTS["bank_manifest"])
    bank_source = dataset(
        DATASET_ROOT, bank_manifest, "train", seed=42, families=("soft_body",),
    )
    stage, bank, routing = exporter.load_model(args, config, bank_source)
    return config, manifest, stage, bank, routing


@torch.no_grad()
def predict_batch(stage, bank, batch: dict, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    routed = stage.routed_path(**model_inputs(batch))
    selected = [
        bank.retrieve_uids(
            uid,
            batch["dino"][index],
            batch["dino_valid"][index] & batch["input_mask"][index],
            split,
        )
        for index, uid in enumerate(batch["uid"])
    ]
    interaction = stage.interaction(
        routed.reference_shape,
        routed.position,
        batch["input_mask"],
        batch["floor_z"],
        routed.physical_hidden,
        batch.get("boundary_point"),
        batch.get("boundary_normal"),
        batch.get("boundary_mask"),
    )
    envelope, _, _, _ = causal_com_floor_multibounce_envelope(
        routed.com, routed.radius, batch["floor_z"],
    )
    phase = multi_bounce_envelope_phase_clock(envelope)
    query = (routed.reference_shape / routed.radius[:, None, None])[:, None]
    query = query.expand(-1, routed.position.shape[1], -1, -1)
    deformation = stage.memory(
        torch.cat((query, interaction), -1),
        phase,
        batch["input_mask"],
        routed.radius,
        bank,
        selected,
    )
    deformation = torch.where(
        routed.route[:, None, None, None].eq(0),
        torch.zeros_like(deformation),
        deformation,
    )
    future = reconstruct_positions(
        routed.com, routed.rotation, routed.reference_shape, deformation,
    )
    boundaries = (
        {
            "boundary_point": batch["boundary_point"],
            "boundary_normal": batch["boundary_normal"],
            "boundary_mask": batch["boundary_mask"],
        }
        if all(
            key in batch
            for key in ("boundary_point", "boundary_normal", "boundary_mask")
        )
        else floor_as_boundary(batch["floor_z"])
    )
    projected, _, _ = project_soft_nonpenetration(
        future, batch["input_mask"], **boundaries,
    )
    future = torch.where(
        routed.route[:, None, None, None].eq(0), future, projected,
    )
    return future, routed.radius


def case_rows(
    future: torch.Tensor,
    radius: torch.Tensor,
    batch: dict,
    split: str,
) -> list[dict]:
    squared = (future - batch["target"]).square().sum(-1)
    mask = batch["target_mask"].to(squared.dtype)
    frame_error = torch.sqrt(
        (squared * mask).sum(-1) / mask.sum(-1).clamp_min(1.0)
    ) / radius[:, None].clamp_min(1e-8)
    weight = mask.unsqueeze(-1)
    denominator = weight.sum(-2).clamp_min(1.0)
    predicted_com = (future * weight).sum(-2) / denominator
    target_com = (batch["target"] * weight).sum(-2) / denominator
    com_error = torch.linalg.vector_norm(predicted_com - target_com, dim=-1)
    com_error = com_error / radius[:, None].clamp_min(1e-8)
    frame_error = frame_error.detach().cpu().numpy()
    com_error = com_error.detach().cpu().numpy()
    rows = []
    for index, uid in enumerate(batch["uid"]):
        family_value = batch["family"][index]
        family = "soft" if str(family_value).startswith("soft") else "rigid"
        row = {
            "split": split,
            "uid": uid,
            "family": family,
            "environment": batch["environment"][index],
            "episode_id": batch["episode_id"][index],
        }
        for name, region in HORIZONS.items():
            row[f"point_{name}"] = float(frame_error[index, region].mean())
            row[f"com_{name}"] = float(com_error[index, region].mean())
        rows.append(row)
    return rows


def aggregate(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    by_uid = defaultdict(list)
    for row in rows:
        by_uid[(row["split"], row["family"], row["environment"], row["uid"])].append(row)

    uid_rows = []
    for (split, family, environment, uid), cases in sorted(by_uid.items()):
        record = {
            "split": split,
            "family": family,
            "environment": environment,
            "uid": uid,
            "rollouts": len(cases),
        }
        for metric in METRICS:
            record[metric] = float(np.mean([case[metric] for case in cases]))
        uid_rows.append(record)

    groups = defaultdict(list)
    for row in uid_rows:
        groups[(row["split"], row["family"], row["environment"])].append(row)

    summary = []
    for (split, family, environment), values in sorted(groups.items()):
        record = {
            "split": split,
            "family": family,
            "environment": environment,
            "uids": len(values),
            "rollouts": sum(value["rollouts"] for value in values),
        }
        for metric in METRICS:
            array = np.asarray([value[metric] for value in values], dtype=np.float64)
            record[metric] = {
                "mean": float(array.mean()),
                "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
                "median": float(np.median(array)),
                "q25": float(np.quantile(array, 0.25)),
                "q75": float(np.quantile(array, 0.75)),
                "min": float(array.min()),
                "max": float(array.max()),
            }
        summary.append(record)
    return uid_rows, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--splits", nargs="+", choices=("validation", "test"),
        default=("validation", "test"),
    )
    parser.add_argument("--allow-sealed-test", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit-batches", type=int)
    args = parser.parse_args()
    if "test" in args.splits and not args.allow_sealed_test:
        raise ValueError("test evaluation requires --allow-sealed-test")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    started = time.time()
    _, manifest, stage, bank, routing = load_pipeline(args.device)
    rows = []
    split_counts = {}
    for split in args.splits:
        source = dataset(
            DATASET_ROOT,
            manifest,
            split,
            seed=42,
            allow_sealed_test=(split == "test" and args.allow_sealed_test),
        )
        loader = DataLoader(
            source,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_with_boundary_padding,
        )
        completed = 0
        for batch_index, batch in enumerate(loader):
            if args.limit_batches is not None and batch_index >= args.limit_batches:
                break
            batch = {
                key: value.to(args.device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            future, radius = predict_batch(stage, bank, batch, split)
            rows.extend(case_rows(future, radius, batch, split))
            completed += len(batch["uid"])
            print(
                f"{split}: {completed}/{len(source)} cases",
                end="\r",
                flush=True,
            )
        print()
        split_counts[split] = {"available": len(source), "evaluated": completed}

    uid_rows, summary = aggregate(rows)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "case_metrics.csv", rows)
    write_csv(output / "uid_metrics.csv", uid_rows)
    report = {
        "contract": "held_out_trajectory_accuracy_v1",
        "seed": 42,
        "device": args.device,
        "batch_size": args.batch_size,
        "sealed_test_authorized": bool(args.allow_sealed_test),
        "horizons": {
            "early_2_20": [2, 20],
            "middle_21_40": [21, 40],
            "late_41_60": [41, 60],
            "full_2_60": [2, 60],
        },
        "metrics": {
            "point": (
                "per-frame RMS corresponding-point distance divided by object radius"
            ),
            "com": (
                "per-frame distance between masked predicted and target centres of mass "
                "divided by object radius"
            ),
            "aggregation": (
                "frames averaged within rollout, rollouts averaged within UID, then "
                "summary statistics computed across UIDs"
            ),
        },
        "split_counts": split_counts,
        "routing_thresholds": routing,
        "artifact_sha256": {name: sha256(path) for name, path in ARTIFACTS.items()},
        "elapsed_seconds": time.time() - started,
        "summary": summary,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"split_counts": split_counts, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
