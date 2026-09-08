#!/usr/bin/env python3
"""Compare selected soft deformation predictions with canonical ground truth."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/evaluation_component_behaviour_v1"))

import evaluate as component_evaluation  # noqa: E402
import export_material_routed_deformation_trajectory as exporter  # noqa: E402
from dino_mechanics_memory.config import V5Config  # noqa: E402
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs, targets_and_stages  # noqa: E402
from dino_mechanics_memory.losses import (  # noqa: E402
    causal_com_floor_multibounce_envelope,
    multi_bounce_envelope_phase_clock,
)


ARTIFACTS = component_evaluation.ARTIFACTS
DATASET_ROOT = ROOT / "new_datasets"
DEFAULT_OUTPUT = ROOT / "runs/evaluation_soft_ground_truth_v1"


def batch_one(sample: dict, device: torch.device) -> dict:
    return {
        key: (value[None].to(device) if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }


def masked_rms(field: torch.Tensor, mask: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    count = mask.sum(-1).clamp_min(1)
    squared = field.square().sum(-1)
    return torch.sqrt((squared * mask).sum(-1) / count + 1e-12) / radius[:, None]


def centred_correlation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left - left.mean(-1, keepdim=True)
    right = right - right.mean(-1, keepdim=True)
    return F.cosine_similarity(left, right, dim=-1, eps=1e-8)


def field_cosine(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    predicted_frame: int,
    target_frame: int,
) -> float:
    valid = mask[0, predicted_frame] & mask[0, target_frame]
    left = predicted[0, predicted_frame, valid].reshape(-1)
    right = target[0, target_frame, valid].reshape(-1)
    return float(F.cosine_similarity(left[None], right[None], dim=-1, eps=1e-8)[0])


def contact_energy_share(
    field: torch.Tensor,
    reference_shape: torch.Tensor,
    target_rotation: torch.Tensor,
    point_mask: torch.Tensor,
    frame: int,
) -> float:
    floor_up = target_rotation[0, frame, :, 2]
    height = reference_shape[0] @ floor_up
    valid_height = height[point_mask[0]]
    low = valid_height.min()
    high = valid_height.max()
    band = point_mask[0] & (height <= low + 0.25 * (high - low).clamp_min(1e-6))
    energy = field[0, frame].square().sum(-1)
    return float(energy[band].sum() / energy[point_mask[0]].sum().clamp_min(1e-12))


def top_quartile_overlap(
    predicted: torch.Tensor,
    target: torch.Tensor,
    point_mask: torch.Tensor,
    predicted_frame: int,
    target_frame: int,
) -> float:
    valid = point_mask[0]
    predicted_magnitude = predicted[0, predicted_frame].norm(dim=-1)
    target_magnitude = target[0, target_frame].norm(dim=-1)
    kept = int(valid.sum())
    count = max(1, math.ceil(0.25 * kept))
    indices = torch.where(valid)[0]
    predicted_top = set(indices[predicted_magnitude[valid].topk(count).indices].tolist())
    target_top = set(indices[target_magnitude[valid].topk(count).indices].tolist())
    return len(predicted_top & target_top) / len(predicted_top | target_top)


def summarise(rows: list[dict]) -> dict:
    metrics = [key for key in rows[0] if key not in {
        "split", "environment", "uid", "episode_id", "rollouts"
    }]
    result = {}
    for split in ("validation", "test"):
        subset = [row for row in rows if row["split"] == split]
        result[split] = {"uids": len(subset)}
        for metric in metrics:
            values = np.asarray([row[metric] for row in subset], dtype=np.float64)
            result[split][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "median": float(np.median(values)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--splits", nargs="+", choices=("validation", "test"), default=("validation", "test"))
    parser.add_argument("--allow-sealed-test", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if "test" in args.splits and not args.allow_sealed_test:
        raise ValueError("test evaluation requires --allow-sealed-test")

    started = time.time()
    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(ARTIFACTS["config"].read_text()))
    bank_manifest = load_manifest(ARTIFACTS["bank_manifest"])
    bank_source = dataset(DATASET_ROOT, bank_manifest, "train", seed=42, families=("soft_body",))
    stage, bank, _ = exporter.load_model(
        argparse.Namespace(device=args.device, **ARTIFACTS), config, bank_source
    )

    case_rows: list[dict] = []
    for split in args.splits:
        source = dataset(
            DATASET_ROOT,
            bank_manifest,
            split,
            seed=42,
            families=("soft_body",),
            allow_sealed_test=(split == "test" and args.allow_sealed_test),
        )
        with torch.inference_mode():
            for sample in source:
                batch = batch_one(sample, device)
                routed = stage.routed_path(**model_inputs(batch))
                selected = [bank.retrieve_uids(
                    sample["uid"],
                    batch["dino"][0],
                    batch["dino_valid"][0] & batch["input_mask"][0],
                    split,
                )]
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
                    routed.com, routed.radius, batch["floor_z"]
                )
                phase = multi_bounce_envelope_phase_clock(envelope)
                query = (routed.reference_shape / routed.radius[:, None, None])[:, None]
                query = query.expand(-1, routed.position.shape[1], -1, -1)
                predicted = stage.memory(
                    torch.cat((query, interaction), -1),
                    phase,
                    batch["input_mask"],
                    routed.radius,
                    bank,
                    selected,
                )
                targets, _ = targets_and_stages(batch)
                valid = (
                    batch["target_mask"]
                    & batch["input_mask"][:, None]
                    & targets.valid_rotation[:, :, None]
                )
                predicted_rms = masked_rms(predicted, valid, targets.radius)
                target_rms = masked_rms(targets.displacement, valid, targets.radius)
                predicted_peak = int(predicted_rms[0].argmax())
                target_peak = int(target_rms[0].argmax())
                difference = predicted - targets.displacement
                canonical_rmse = float(masked_rms(difference, valid, targets.radius).mean())

                case_rows.append({
                    "split": split,
                    "environment": sample["environment"],
                    "uid": sample["uid"],
                    "episode_id": sample["episode_id"],
                    "predicted_peak_deformation_fraction": float(predicted_rms[0, predicted_peak]),
                    "target_peak_deformation_fraction": float(target_rms[0, target_peak]),
                    "peak_deformation_absolute_error": float(
                        (predicted_rms[0, predicted_peak] - target_rms[0, target_peak]).abs()
                    ),
                    "predicted_peak_frame": predicted_peak + 2,
                    "target_peak_frame": target_peak + 2,
                    "peak_timing_absolute_error_frames": abs(predicted_peak - target_peak),
                    "magnitude_trajectory_correlation": float(
                        centred_correlation(predicted_rms, target_rms)[0]
                    ),
                    "canonical_deformation_rmse_normalised": canonical_rmse,
                    "peak_field_cosine_phase_aligned": field_cosine(
                        predicted, targets.displacement, valid, predicted_peak, target_peak
                    ),
                    "peak_field_cosine_same_frame": field_cosine(
                        predicted, targets.displacement, valid, target_peak, target_peak
                    ),
                    "peak_top_quartile_jaccard": top_quartile_overlap(
                        predicted, targets.displacement, batch["input_mask"], predicted_peak, target_peak
                    ),
                    "predicted_contact_energy_fraction": contact_energy_share(
                        predicted,
                        targets.reference_shape,
                        targets.rotation,
                        batch["input_mask"],
                        predicted_peak,
                    ),
                    "target_contact_energy_fraction": contact_energy_share(
                        targets.displacement,
                        targets.reference_shape,
                        targets.rotation,
                        batch["input_mask"],
                        target_peak,
                    ),
                })
        print(f"{split}: {sum(row['split'] == split for row in case_rows)} rollouts")

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in case_rows:
        grouped[(row["split"], row["uid"])].append(row)
    uid_rows = []
    identity = {"split", "environment", "uid", "episode_id"}
    metric_names = [key for key in case_rows[0] if key not in identity]
    for (split, uid), rows in sorted(grouped.items()):
        record = {
            "split": split,
            "environment": rows[0]["environment"],
            "uid": uid,
            "rollouts": len(rows),
        }
        for metric in metric_names:
            record[metric] = float(np.mean([row[metric] for row in rows]))
        uid_rows.append(record)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "soft_ground_truth_cases.csv", case_rows)
    write_csv(output / "soft_ground_truth_uid.csv", uid_rows)
    report = {
        "contract": "evaluation_soft_ground_truth_v1",
        "seed": 42,
        "device": args.device,
        "sealed_test_authorized": bool(args.allow_sealed_test),
        "metric_notes": {
            "gauge": "prediction and target use the same reference-centred Kabsch canonical frame",
            "aggregation": "rollouts averaged within UID before split summaries",
            "magnitude_trajectory_correlation": "Pearson correlation between predicted and target radius-normalised canonical RMS deformation over frames 2--60",
            "peak_field_cosine_phase_aligned": "cosine similarity of flattened canonical vector fields at each trajectory's own peak frame",
            "peak_top_quartile_jaccard": "Jaccard overlap between the 25% most-displaced points at each trajectory's own peak",
            "contact_energy_fraction": "fraction of peak squared displacement in the lowest geometric quartile defined at the target peak orientation",
        },
        "summary": summarise(uid_rows),
        "elapsed_seconds": time.time() - started,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
