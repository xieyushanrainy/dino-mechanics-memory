#!/usr/bin/env python3
"""Evaluate routing, rigid contact, and soft deformation for the selected system."""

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


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dino_mechanics_memory.canonical_geometry import rotation_geodesic  # noqa: E402
from dino_mechanics_memory.config import V5Config  # noqa: E402
from dino_mechanics_memory.contact_corrector import point_plane_distance  # noqa: E402
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs, targets_and_stages  # noqa: E402
from dino_mechanics_memory.losses import (  # noqa: E402
    causal_com_floor_multibounce_envelope,
    causal_visual_deformation_loss,
    multi_bounce_envelope_phase_clock,
)
from dino_mechanics_memory.model import reconstruct_positions  # noqa: E402
from dino_mechanics_memory.validation_panels import classify_boundary_panel  # noqa: E402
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
DEFAULT_OUTPUT = ROOT / "runs/evaluation_component_behaviour_v1"
ROUTE_NAMES = ("confident_rigid", "confident_soft", "uncertain")


def batch_one(sample: dict, device: torch.device) -> dict:
    return {
        key: (value[None].to(device) if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }


def finite_mean(values: list[float]) -> float | None:
    kept = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    return float(kept.mean()) if kept.size else None


def finite_summary(values: list[float]) -> dict:
    kept = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if not kept.size:
        return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
    return {
        "n": int(kept.size),
        "mean": float(kept.mean()),
        "std": float(kept.std(ddof=1)) if kept.size > 1 else 0.0,
        "median": float(np.median(kept)),
        "min": float(kept.min()),
        "max": float(kept.max()),
    }


def aggregate_uid(rows: list[dict], keys: tuple[str, ...], metrics: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys) + (row["uid"],)].append(row)
    uid_rows = []
    for group, cases in sorted(grouped.items()):
        record = {key: value for key, value in zip(keys, group[:-1])}
        record.update(uid=group[-1], rollouts=len(cases))
        for metric in metrics:
            values = [float(case[metric]) for case in cases if case.get(metric) is not None]
            record[metric] = finite_mean(values)
        uid_rows.append(record)
    summaries = []
    by_group = defaultdict(list)
    for row in uid_rows:
        by_group[tuple(row[key] for key in keys)].append(row)
    for group, records in sorted(by_group.items()):
        summary = {key: value for key, value in zip(keys, group)}
        summary.update(uids=len(records), rollouts=sum(row["rollouts"] for row in records))
        for metric in metrics:
            summary[metric] = finite_summary([
                float(row[metric]) for row in records if row[metric] is not None
            ])
        summaries.append(summary)
    return uid_rows, summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    return float(((positive[:, None] > negative[None]).mean() + 0.5 * (positive[:, None] == negative[None]).mean()))


def routing_summary(uid_rows: list[dict]) -> dict:
    labels = np.asarray([row["target_soft"] for row in uid_rows], dtype=np.int64)
    scores = np.asarray([row["p_soft"] for row in uid_rows], dtype=np.float64)
    predicted = scores >= 0.5
    tp = int(((predicted == 1) & (labels == 1)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    routes = {name: sum(row["route"] == name for row in uid_rows) for name in ROUTE_NAMES}
    by_target = {}
    for target_name, target_value in (("rigid", 0), ("soft", 1)):
        subset = [row for row in uid_rows if row["target_soft"] == target_value]
        by_target[target_name] = {
            "uids": len(subset),
            "routes": {name: sum(row["route"] == name for row in subset) for name in ROUTE_NAMES},
            "p_soft": finite_summary([row["p_soft"] for row in subset]),
        }
    return {
        "uids": len(uid_rows),
        "auroc": binary_auc(labels, scores),
        "balanced_accuracy_at_0p5": 0.5 * (tpr + tnr),
        "brier": float(np.mean((scores - labels) ** 2)),
        "confusion_at_0p5": {"true_rigid_pred_rigid": tn, "true_rigid_pred_soft": fp,
                              "true_soft_pred_rigid": fn, "true_soft_pred_soft": tp},
        "routes": routes,
        "confident_coverage": (routes["confident_rigid"] + routes["confident_soft"]) / max(len(uid_rows), 1),
        "by_target": by_target,
    }


def frame_mean(values: torch.Tensor, selection: torch.Tensor) -> float:
    count = int(selection.sum())
    return float(values[selection].mean()) if count else float("nan")


def contact_metrics(position: torch.Tensor, com: torch.Tensor, target: torch.Tensor,
                    target_mask: torch.Tensor, radius: torch.Tensor,
                    boundaries: dict) -> dict:
    valid = target_mask[..., None] & boundaries["boundary_mask"][:, None, None]
    predicted_distance = point_plane_distance(
        position, boundaries["boundary_point"], boundaries["boundary_normal"],
    ).masked_fill(~valid, torch.inf).amin((2, 3)) / radius[:, None]
    target_plane_distance = point_plane_distance(
        target, boundaries["boundary_point"], boundaries["boundary_normal"],
    ).masked_fill(~valid, torch.inf).amin(2) / radius[:, None, None]
    target_minimum = target_plane_distance.amin(-1)
    contact = target_minimum <= 0.02
    persistent = contact & torch.cat((torch.zeros_like(contact[:, :1]), contact[:, :-1]), 1)
    weights = target_mask[..., None]
    target_com = (target * weights).sum(2) / weights.sum(2).clamp_min(1)
    target_speed = torch.linalg.vector_norm(target_com[:, 1:] - target_com[:, :-1], dim=-1) / radius[:, None]
    predicted_velocity = (com[:, 1:] - com[:, :-1]) / radius[:, None, None]
    rest = contact[:, 1:] & (target_speed <= 0.01)

    tangential = []
    for frame in range(predicted_velocity.shape[1]):
        if not bool(rest[0, frame]):
            continue
        active = (target_plane_distance[0, frame + 1] <= 0.02) & boundaries["boundary_mask"][0]
        normals = boundaries["boundary_normal"][0, active]
        velocity = predicted_velocity[0, frame]
        if len(normals):
            gram_inverse = torch.linalg.pinv(normals @ normals.T)
            velocity = velocity - normals.T @ gram_inverse @ normals @ velocity
        tangential.append(float(torch.linalg.vector_norm(velocity)))

    return {
        "penetrating_frame_rate": float((predicted_distance < -0.005).float().mean()),
        "mean_penetration_depth": float(torch.relu(-predicted_distance).mean()),
        "false_floating_rate": frame_mean((predicted_distance > 0.05).float(), contact),
        "false_rebound_rate": frame_mean((predicted_distance > 0.05).float(), persistent),
        "rest_mean_com_speed": frame_mean(torch.linalg.vector_norm(predicted_velocity, dim=-1), rest),
        "rest_moving_frame_rate": frame_mean((torch.linalg.vector_norm(predicted_velocity, dim=-1) > 0.01).float(), rest),
        "rest_mean_tangential_speed": float(np.mean(tangential)) if tangential else float("nan"),
        "rest_sliding_frame_rate": float(np.mean(np.asarray(tangential) > 0.01)) if tangential else float("nan"),
    }


def trajectory_metrics(position: torch.Tensor, com: torch.Tensor, rotation: torch.Tensor,
                       batch: dict, radius: torch.Tensor, contact: torch.Tensor) -> dict:
    squared = (position - batch["target"]).square().sum(-1)
    mask = batch["target_mask"].to(squared.dtype)
    point = torch.sqrt((squared * mask).sum(-1) / mask.sum(-1).clamp_min(1)) / radius[:, None]
    weight = mask[..., None]
    target_com = (batch["target"] * weight).sum(2) / weight.sum(2).clamp_min(1)
    com_error = torch.linalg.vector_norm(com - target_com, dim=-1) / radius[:, None]
    targets, _ = targets_and_stages(batch)
    rotation_error = rotation_geodesic(rotation, targets.rotation) * 180 / torch.pi
    rotation_valid = targets.valid_rotation
    return {
        "point_error": frame_mean(point, torch.ones_like(contact)),
        "com_error": frame_mean(com_error, torch.ones_like(contact)),
        "rotation_error_deg": frame_mean(rotation_error, rotation_valid),
        "contact_point_error": frame_mean(point, contact),
        "noncontact_point_error": frame_mean(point, ~contact),
        "contact_com_error": frame_mean(com_error, contact),
        "noncontact_com_error": frame_mean(com_error, ~contact),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--splits", nargs="+", choices=("validation", "test"), default=("validation", "test"))
    parser.add_argument("--allow-sealed-test", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit-cases", type=int)
    args = parser.parse_args()
    if "test" in args.splits and not args.allow_sealed_test:
        raise ValueError("test evaluation requires --allow-sealed-test")

    started = time.time()
    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(ARTIFACTS["config"].read_text()))
    manifest = load_manifest(ARTIFACTS["manifest"])
    bank_manifest = load_manifest(ARTIFACTS["bank_manifest"])
    bank_source = dataset(DATASET_ROOT, bank_manifest, "train", seed=42, families=("soft_body",))
    stage, bank, thresholds = exporter.load_model(argparse.Namespace(device=args.device, **ARTIFACTS), config, bank_source)

    routing_rows = []
    rigid_rows = []
    soft_rows = []
    soft_fields = (
        "objective", "causal_envelope", "temporal_smoothness", "spatial_smoothness",
        "peak_deformation_fraction", "peak_timing_error_frames", "envelope_correlation",
        "precontact_deformation_fraction", "compression_direction", "restoration_direction",
        "preimpact", "restore_or_terminal", "strain_cap", "contact_energy_fraction",
        "top_no_down", "causal_bounce_count", "causal_secondary_bounce_scale",
    )

    for split in args.splits:
        source = dataset(DATASET_ROOT, manifest, split, seed=42,
                         allow_sealed_test=(split == "test" and args.allow_sealed_test))
        routed_seen = set()
        rigid_count = 0
        with torch.inference_mode():
            for sample in source:
                family = "soft" if str(sample["family"]).startswith("soft") else "rigid"
                route_key = (split, sample["uid"], sample["environment"])
                need_route = route_key not in routed_seen
                need_rigid = family == "rigid" and (
                    args.limit_cases is None or rigid_count < args.limit_cases
                )
                if not need_route and not need_rigid:
                    continue
                batch = batch_one(sample, device)
                routed = stage.routed_path(**model_inputs(batch))
                route = ROUTE_NAMES[int(routed.route[0])]
                if need_route:
                    routing_rows.append({
                        "split": split, "environment": sample["environment"], "uid": sample["uid"],
                        "target": family, "target_soft": int(family == "soft"),
                        "p_soft": float(routed.p_soft[0]), "route": route,
                    })
                    routed_seen.add(route_key)
                if family != "rigid":
                    continue
                if not need_rigid:
                    continue
                rigid_count += 1
                boundaries = {key: batch[key] for key in (
                    "boundary_point", "boundary_normal", "boundary_velocity", "boundary_mask"
                )}
                target_distance = point_plane_distance(
                    batch["target"], boundaries["boundary_point"], boundaries["boundary_normal"],
                )
                valid = batch["target_mask"][..., None] & boundaries["boundary_mask"][:, None, None]
                target_minimum = target_distance.masked_fill(~valid, torch.inf).amin((2, 3)) / routed.radius[:, None]
                contact = target_minimum <= 0.02
                panel = classify_boundary_panel(
                    sample["environment"], batch["target"], batch["target_mask"], routed.radius,
                    boundaries["boundary_point"], boundaries["boundary_normal"], boundaries["boundary_mask"],
                )
                zero_deformation = torch.zeros_like(routed.global_output.canonical_displacement)
                global_position = reconstruct_positions(
                    routed.global_output.com, routed.global_output.rotation,
                    routed.reference_shape, zero_deformation,
                )
                for path, position, com in (
                    ("global", global_position, routed.global_output.com),
                    ("final_rigid", routed.position, routed.com),
                ):
                    rigid_rows.append({
                        "split": split, "environment": sample["environment"], "panel": panel,
                        "path": path, "uid": sample["uid"], "episode_id": sample["episode_id"],
                        **trajectory_metrics(position, com, routed.rotation, batch, routed.radius, contact),
                        **contact_metrics(position, com, batch["target"], batch["target_mask"],
                                          routed.radius, boundaries),
                    })

        soft_source = dataset(
            DATASET_ROOT, bank_manifest, split, seed=42, families=("soft_body",),
            allow_sealed_test=(split == "test" and args.allow_sealed_test),
        )
        soft_count = 0
        with torch.inference_mode():
            for sample in soft_source:
                if args.limit_cases is not None and soft_count >= args.limit_cases:
                    break
                soft_count += 1
                batch = batch_one(sample, device)
                routed = stage.routed_path(**model_inputs(batch))
                selected = [bank.retrieve_uids(
                    sample["uid"], batch["dino"][0],
                    batch["dino_valid"][0] & batch["input_mask"][0], split,
                )]
                interaction = stage.interaction(
                    routed.reference_shape, routed.position, batch["input_mask"], batch["floor_z"],
                    routed.physical_hidden, batch.get("boundary_point"), batch.get("boundary_normal"),
                    batch.get("boundary_mask"),
                )
                envelope, _, _, _ = causal_com_floor_multibounce_envelope(routed.com, routed.radius, batch["floor_z"])
                phase = multi_bounce_envelope_phase_clock(envelope)
                query = (routed.reference_shape / routed.radius[:, None, None])[:, None]
                query = query.expand(-1, routed.position.shape[1], -1, -1)
                deformation = stage.memory(
                    torch.cat((query, interaction), -1), phase, batch["input_mask"],
                    routed.radius, bank, selected,
                )
                loss = causal_visual_deformation_loss(
                    deformation, routed.com, batch["input_mask"], routed.radius, batch["floor_z"],
                    batch["neighbour_indices"], batch["neighbour_mask"],
                    routed.reference_shape, routed.rotation,
                )
                values = {
                    "objective": loss.total, "causal_envelope": loss.envelope,
                    "temporal_smoothness": loss.temporal, "spatial_smoothness": loss.spatial,
                    "peak_deformation_fraction": loss.peak_magnitude,
                    "peak_timing_error_frames": loss.peak_timing_error,
                    "envelope_correlation": loss.envelope_correlation,
                    "precontact_deformation_fraction": loss.precontact_magnitude,
                    "compression_direction": loss.compression, "restoration_direction": loss.restoration,
                    "preimpact": loss.preimpact, "restore_or_terminal": loss.restore_or_terminal,
                    "strain_cap": loss.strain_cap, "contact_energy_fraction": loss.contact_energy_fraction,
                    "top_no_down": loss.top_no_down, "causal_bounce_count": loss.bounce_count,
                    "causal_secondary_bounce_scale": loss.secondary_bounce_scale,
                }
                soft_rows.append({
                    "split": split, "environment": sample["environment"], "uid": sample["uid"],
                    "episode_id": sample["episode_id"],
                    **{key: float(value) for key, value in values.items()},
                })
        print(f"{split}: routing environments={len(routed_seen)}, rigid cases={rigid_count}, soft cases={soft_count}")

    rigid_metrics = tuple(key for key in rigid_rows[0] if key not in {
        "split", "environment", "panel", "path", "uid", "episode_id"
    })
    routing_uid, routing_group = aggregate_uid(
        routing_rows, ("split", "environment", "target", "target_soft", "route"), ("p_soft",),
    )
    rigid_uid, rigid_group = aggregate_uid(
        rigid_rows, ("split", "environment", "panel", "path"), rigid_metrics,
    )
    soft_uid, soft_group = aggregate_uid(soft_rows, ("split", "environment"), soft_fields)

    routing_overall = {}
    for split in args.splits:
        unique = {}
        for row in routing_rows:
            if row["split"] == split:
                unique[row["uid"]] = row
        routing_overall[split] = routing_summary(list(unique.values()))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "routing_cases.csv", routing_rows)
    write_csv(output / "routing_uid.csv", routing_uid)
    write_csv(output / "rigid_cases.csv", rigid_rows)
    write_csv(output / "rigid_uid.csv", rigid_uid)
    write_csv(output / "soft_cases.csv", soft_rows)
    write_csv(output / "soft_uid.csv", soft_uid)
    report = {
        "contract": "evaluation_component_behaviour_v1", "seed": 42,
        "device": args.device, "sealed_test_authorized": bool(args.allow_sealed_test),
        "routing_thresholds": thresholds,
        "metric_notes": {
            "aggregation": "rollouts averaged within UID before means and sample standard deviations across UIDs",
            "rigid_point_error": "mean over frames of radius-normalised RMS corresponding-point distance",
            "contact": "ground-truth contact when minimum point-plane distance <= 0.02 radii",
            "penetration": "predicted minimum point-plane distance < -0.005 radii",
            "false_floating": "predicted minimum distance > 0.05 radii during ground-truth contact",
            "false_rebound": "false floating during contact persistent from the preceding frame",
            "rest": "ground-truth contact and COM speed <= 0.01 radii per frame",
            "sliding": "predicted COM velocity projected into the tangent subspace of active ground-truth contact planes during rest",
            "soft": "causal plausibility diagnostics computed from routed COM and predicted canonical offsets; not direct ground-truth deformation error",
        },
        "routing_overall": routing_overall,
        "routing_groups": routing_group,
        "rigid_groups": rigid_group,
        "soft_groups": soft_group,
        "elapsed_seconds": time.time() - started,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"routing": routing_overall, "rigid_groups": len(rigid_group),
                      "soft_groups": soft_group, "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
