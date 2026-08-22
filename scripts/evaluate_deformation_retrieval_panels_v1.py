#!/usr/bin/env python3
"""Evaluate self, leave-one-out, and unseen-query deformation panels."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dino_mechanics_memory.config import V5Config  # noqa: E402
from dino_mechanics_memory.data import (  # noqa: E402
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.losses import (  # noqa: E402
    EVENT_PHASES, event_stabilized_deformation_mse,
)
from dino_mechanics_memory.memory import V5MemoryBank, V5MemoryFirstModule  # noqa: E402
from dino_mechanics_memory.staging import module_sha256  # noqa: E402
from dino_mechanics_memory.training import (  # noqa: E402
    build_interaction_module, load_selected_rigid_path,
)


def prefixed_state(checkpoint: dict, prefix: str) -> dict:
    state = {
        key.removeprefix(prefix): value
        for key, value in checkpoint["model"].items()
        if key.startswith(prefix)
    }
    if not state:
        raise ValueError(f"checkpoint has no {prefix!r} state")
    return state


def summarize(per_uid: dict[str, dict]) -> dict:
    losses = sorted(row["loss"] for row in per_uid.values())
    amplitude = sorted(row["amplitude_fraction"] for row in per_uid.values())
    worst_uid = max(per_uid, key=lambda uid: per_uid[uid]["loss"])
    p90 = losses[min(len(losses) - 1, math.ceil(0.9 * len(losses)) - 1)]
    result = {
        "uid_count": len(losses),
        "mean_uid_loss": sum(losses) / len(losses),
        "median_uid_loss": float(torch.tensor(losses).median()),
        "p90_uid_loss": p90,
        "worst_uid": worst_uid,
        "worst_uid_loss": per_uid[worst_uid]["loss"],
        "mean_uid_amplitude_fraction": sum(amplitude) / len(amplitude),
        "near_zero_uid_count": sum(value < 0.1 for value in amplitude),
    }
    if all("counterfactual_loss" in row for row in per_uid.values()):
        result.update({
            "mean_counterfactual_loss": sum(
                row["counterfactual_loss"] for row in per_uid.values()
            ) / len(per_uid),
            "mean_source_sensitivity": sum(
                row["source_sensitivity"] for row in per_uid.values()
            ) / len(per_uid),
            "top3_better_uid_count": sum(
                row["loss"] < row["counterfactual_loss"]
                for row in per_uid.values()
            ),
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--rigid-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--panels", nargs="+",
        choices=("train_self", "train_leave_one_out", "validation_normal"),
        default=("train_self", "train_leave_one_out", "validation_normal"),
    )
    parser.add_argument("--hard-uids-output", type=Path)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = V5Config.from_dict(checkpoint["config"])
    manifest = load_manifest(args.manifest)
    training = dataset(
        args.dataset, manifest, "train", families=("soft_body",), seed=args.seed,
    )
    validation = dataset(
        args.dataset, manifest, "validation", families=("soft_body",), seed=args.seed,
    )
    bank = V5MemoryBank.load(args.bank, training.uids)
    if checkpoint.get("metadata", {}).get("bank_content_sha256") != bank.content_sha256:
        raise ValueError("checkpoint and bank content hashes do not match")

    rigid, _ = load_selected_rigid_path(
        config,
        args.rigid_run / f"global/seed{args.seed}/best.pt",
        args.rigid_run / f"linear_contact/seed{args.seed}/best.pt",
        args.rigid_run / f"angular_contact/seed{args.seed}/best.pt",
    )
    if checkpoint.get("protected", {}).get("selected_rigid_path") != module_sha256(rigid):
        raise ValueError("checkpoint and corrected rigid path do not match")
    interaction = build_interaction_module(config)
    interaction.load_state_dict(prefixed_state(checkpoint, "interaction."), strict=True)
    memory = V5MemoryFirstModule(
        query_dim=config.model.interaction_dim + 3,
        hidden_dim=config.model.hidden_dim,
        heads=config.model.heads,
        reader_variant=(
            "film_gated"
            if checkpoint.get("options", {}).get("film_gated_memory", False)
            else "attention"
        ),
    )
    memory.load_state_dict(prefixed_state(checkpoint, "memory."), strict=True)
    rigid.eval(); interaction.eval(); memory.eval()

    def evaluate_index(source, index: int, mode: str, counterfactual: bool) -> dict:
        sample = source[index]
        batch = {
            key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else [value]
            for key, value in sample.items()
        }
        uid = sample["uid"]
        with torch.inference_mode():
            targets, stages = targets_and_stages(batch)
            rigid_output = rigid(**model_inputs(batch))
            interaction_output = interaction(
                rigid_output.reference_shape, rigid_output.position,
                batch["input_mask"], batch["floor_z"],
                rigid_output.physical_hidden,
                batch.get("boundary_point"), batch.get("boundary_normal"),
                batch.get("boundary_mask"),
            )
            query = (
                rigid_output.reference_shape / rigid_output.radius[:, None, None]
            )[:, None].expand(-1, config.model.frames, -1, -1)
            selected = (
                [uid, uid, uid] if mode == "self" else
                bank.retrieve_uids(
                    uid, batch["dino"][0],
                    batch["dino_valid"][0] & batch["input_mask"][0],
                    "train" if source is training else "validation",
                )
            )
            predicted = memory(
                torch.cat((query, interaction_output.latent), -1),
                interaction_output.event_time, batch["input_mask"],
                rigid_output.radius, bank, [selected],
            )
            loss = event_stabilized_deformation_mse(
                predicted, targets.displacement, batch["target_mask"],
                targets.valid_rotation, stages.labels[:, 1:], targets.radius,
            )
            zero = event_stabilized_deformation_mse(
                torch.zeros_like(predicted), targets.displacement,
                batch["target_mask"], targets.valid_rotation,
                stages.labels[:, 1:], targets.radius,
            )
            labels = stages.labels[:, 1:]
            phase = torch.zeros_like(labels, dtype=torch.bool)
            for value in EVENT_PHASES:
                phase |= labels.eq(value)
            valid = batch["target_mask"] & targets.valid_rotation[:, :, None] & phase[:, :, None]
            mask = valid[..., None].expand_as(predicted)
            predicted_flat = predicted[mask]
            target_flat = targets.displacement[mask]
            predicted_magnitude = torch.linalg.vector_norm(
                predicted, dim=-1,
            ).masked_select(valid).mean()
            target_magnitude = torch.linalg.vector_norm(
                targets.displacement, dim=-1,
            ).masked_select(valid).mean()
            cosine = torch.dot(predicted_flat, target_flat) / (
                predicted_flat.norm() * target_flat.norm()
            ).clamp_min(1e-12)
            result = {
                "loss": float(loss), "zero_loss": float(zero),
                "amplitude_fraction": float(
                    predicted_magnitude / target_magnitude.clamp_min(1e-12)
                ),
                "cosine": float(cosine), "retrieved_uids": selected,
            }
            if counterfactual:
                farthest = bank.retrieve_farthest_uids(
                    uid, batch["dino"][0],
                    batch["dino_valid"][0] & batch["input_mask"][0],
                    "train" if source is training else "validation",
                )
                farthest_prediction = memory(
                    torch.cat((query, interaction_output.latent), -1),
                    interaction_output.event_time, batch["input_mask"],
                    rigid_output.radius, bank, [farthest],
                )
                farthest_loss = event_stabilized_deformation_mse(
                    farthest_prediction, targets.displacement,
                    batch["target_mask"], targets.valid_rotation,
                    stages.labels[:, 1:], targets.radius,
                )
                result.update({
                    "counterfactual_loss": float(farthest_loss),
                    "source_sensitivity": float(
                        (predicted_flat - farthest_prediction[mask]).norm()
                        / target_flat.norm().clamp_min(1e-12)
                    ),
                    "counterfactual_uids": farthest,
                })
        return result

    panel_specs = {
        "train_self": (training, "self", True, False),
        "train_leave_one_out": (training, "normal", True, True),
        "validation_normal": (validation, "normal", False, True),
    }
    panels = {}
    for panel in args.panels:
        source, mode, rollout_zero_only, counterfactual = panel_specs[panel]
        per_uid = {}
        for position, uid in enumerate(source.uids, start=1):
            indices = source.by_uid[uid]
            if rollout_zero_only:
                indices = [index for index in indices if source.rows[index]["rollout"] == 0]
                if len(indices) != 1:
                    raise ValueError(f"expected one rollout zero for {uid}")
            episodes = [
                evaluate_index(source, index, mode, counterfactual)
                for index in indices
            ]
            metric_keys = ["loss", "zero_loss", "amplitude_fraction", "cosine"]
            if counterfactual:
                metric_keys.extend(("counterfactual_loss", "source_sensitivity"))
            per_uid[uid] = {
                key: sum(row[key] for row in episodes) / len(episodes)
                for key in metric_keys
            }
            per_uid[uid]["episodes"] = len(episodes)
            per_uid[uid]["retrieved_uids"] = episodes[0]["retrieved_uids"]
            if counterfactual:
                per_uid[uid]["counterfactual_uids"] = episodes[0]["counterfactual_uids"]
            print(f"[{panel}] {position}/{len(source.uids)} {uid}", flush=True)
        panels[panel] = {"summary": summarize(per_uid), "per_uid": per_uid}

    payload = {
        "contract": "dmm_deformation_retrieval_panels_v1",
        "checkpoint": str(args.checkpoint),
        "checkpoint_validation": checkpoint.get("validation"),
        "bank_content_sha256": bank.content_sha256,
        "panels": panels,
        "sealed_test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)

    if args.hard_uids_output:
        panel = panels.get("train_leave_one_out")
        if panel is None:
            raise ValueError("hard UID selection requires train_leave_one_out panel")
        count = math.ceil(len(panel["per_uid"]) / 4)
        ranked = sorted(
            panel["per_uid"],
            key=lambda uid: panel["per_uid"][uid]["loss"], reverse=True,
        )
        hard_payload = {
            "contract": "dmm_deformation_training_hard_quartile_v1",
            "selection": "top quartile training rollout-zero leave-one-UID-out loss from prior oracle-gate checkpoint",
            "source_checkpoint": str(args.checkpoint),
            "source_bank_content_sha256": bank.content_sha256,
            "uids": ranked[:count],
            "losses": [panel["per_uid"][uid]["loss"] for uid in ranked[:count]],
            "sealed_test_used": False,
        }
        args.hard_uids_output.parent.mkdir(parents=True, exist_ok=True)
        hard_temporary = args.hard_uids_output.with_suffix(
            args.hard_uids_output.suffix + ".tmp"
        )
        hard_temporary.write_text(json.dumps(hard_payload, indent=2) + "\n")
        hard_temporary.replace(args.hard_uids_output)
    print(json.dumps({name: value["summary"] for name, value in panels.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
