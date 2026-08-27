#!/usr/bin/env python3
"""Export the selected causal multi-bounce v4 model as renderer-ready points.

The output NPZ intentionally uses the contract accepted by
``render_trajectory_video.py``: ``point_positions`` is float32 with shape
``[rollout, frame, point, 3]`` and ``times`` has one value per frame.

Train and validation rows are available by default.  Test rows require the
explicit ``--allow-sealed-test`` acknowledgement; this switch is intended for
authorized simulation/rendering only and does not alter training safeguards.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs
from dino_mechanics_memory.losses import (
    causal_com_floor_multibounce_envelope,
    multi_bounce_envelope_phase_clock,
)
from dino_mechanics_memory.material_routed_contact import load_final_material_routed_path
from dino_mechanics_memory.memory import V5MemoryBank, V5MemoryFirstModule
from dino_mechanics_memory.model import reconstruct_positions
from dino_mechanics_memory.staging import module_sha256
from dino_mechanics_memory.floor_boundary_graph import floor_as_boundary
from dino_mechanics_memory.soft_contact_corrector import project_soft_nonpenetration
from dino_mechanics_memory.training import (
    CausalDirectionalMultiBounceMemoryFirstStageV4,
)
from dino_mechanics_memory.model import V4InteractionEncoder


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json"
DEFAULT_CONFIG = ROOT / "config/deformation_stage1_v1.json"
DEFAULT_CHECKPOINT = ROOT / "runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt"
DEFAULT_GLOBAL = ROOT / "runs/official_rigid_multiboundary_v2/global/seed42/best.pt"
DEFAULT_RIGID = ROOT / "runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt"
DEFAULT_GATE = ROOT / "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt"
DEFAULT_GATE_METRICS = ROOT / "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/metrics.json"
DEFAULT_BANK = ROOT / "runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt"


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", required=True, type=Path)
    value.add_argument("--uid", required=True, help="UID from the approved train or validation split")
    value.add_argument("--environment", help="Optional manifest environment (for example floor or box)")
    value.add_argument("--rollout", type=int, default=0)
    value.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    value.add_argument(
        "--allow-sealed-test", action="store_true",
        help="Acknowledge authorized test-only inference/export; required with --split test",
    )
    value.add_argument("--output", required=True, type=Path)
    value.add_argument("--device", default="cpu")
    value.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    value.add_argument(
        "--bank-manifest", type=Path, default=DEFAULT_MANIFEST,
        help="Approved pure-soft manifest that defines the frozen retrieval bank sources",
    )
    value.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    value.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    value.add_argument("--global-checkpoint", type=Path, default=DEFAULT_GLOBAL)
    value.add_argument("--rigid-checkpoint", type=Path, default=DEFAULT_RIGID)
    value.add_argument("--gate-checkpoint", type=Path, default=DEFAULT_GATE)
    value.add_argument("--gate-metrics", type=Path, default=DEFAULT_GATE_METRICS)
    value.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    return value


def require_file(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def selected_batch(source, uid: str, rollout: int, environment: str | None) -> dict:
    matches = [
        index for index, row in enumerate(source.rows)
        if row["uid"] == uid and int(row["rollout"]) == rollout
        and (environment is None or row.get("environment") == environment)
    ]
    if not matches:
        raise ValueError(
            f"UID {uid!r} rollout {rollout} environment {environment!r} is not available in the selected {source.split} split"
        )
    return next(iter(DataLoader(source, batch_size=1, sampler=matches, num_workers=0)))


def load_model(args, config: V5Config, bank_source):
    routing = json.loads(require_file(args.gate_metrics, "gate metrics").read_text())["routing"]
    routed_path, _ = load_final_material_routed_path(
        config,
        require_file(args.global_checkpoint, "global checkpoint"),
        require_file(args.rigid_checkpoint, "rigid checkpoint"),
        require_file(args.gate_checkpoint, "gate checkpoint"),
        routing["rigid_threshold"], routing["soft_threshold"], args.device,
    )
    interaction = V4InteractionEncoder(
        config.model.interaction_dim, config.model.blocks,
        config.model.dropout, physical_dim=config.model.hidden_dim,
    ).to(args.device)
    # The bank contains only training UIDs, even when this export query is a
    # validation example.
    bank = V5MemoryBank.load(require_file(args.bank, "memory bank"), bank_source.uids)
    memory = V5MemoryFirstModule(
        query_dim=config.model.interaction_dim + 3,
        hidden_dim=config.model.hidden_dim,
        heads=config.model.heads,
    ).to(args.device)
    checkpoint = torch.load(require_file(args.checkpoint, "deformation checkpoint"), map_location=args.device, weights_only=False)
    if checkpoint.get("stage") != "material_routed_causal_directional_multibounce_v4":
        raise ValueError("only the selected causal multi-bounce v4 checkpoint is supported")
    stage = CausalDirectionalMultiBounceMemoryFirstStageV4(
        routed_path, interaction, memory,
    ).to(args.device)
    if checkpoint.get("architecture_contract") != stage.contract_version:
        raise ValueError("deformation checkpoint architecture contract does not match its exporter stage")
    if checkpoint.get("protected", {}).get("material_routed_rigid_path") != module_sha256(routed_path):
        raise ValueError("deformation checkpoint does not protect the selected routed rigid path")
    if checkpoint.get("metadata", {}).get("bank_content_sha256") != bank.content_sha256:
        raise ValueError("deformation checkpoint does not protect this memory bank")
    stage.load_state_dict(checkpoint["model"], strict=True)
    stage.eval()
    return stage, bank, routing


@torch.no_grad()
def predict(stage, bank: V5MemoryBank, batch: dict, split: str) -> tuple[torch.Tensor, dict]:
    routed = stage.routed_path(**model_inputs(batch))
    selected = [bank.retrieve_uids(
        batch["uid"][0], batch["dino"][0],
        batch["dino_valid"][0] & batch["input_mask"][0], split,
    )]
    interaction = stage.interaction(
        routed.reference_shape, routed.position, batch["input_mask"], batch["floor_z"],
        routed.physical_hidden, batch.get("boundary_point"), batch.get("boundary_normal"),
        batch.get("boundary_mask"),
    )
    envelope, peak, _, _ = causal_com_floor_multibounce_envelope(
        routed.com, routed.radius, batch["floor_z"],
    )
    phase_clock = multi_bounce_envelope_phase_clock(envelope)
    normalized_reference = routed.reference_shape / routed.radius[:, None, None]
    query = normalized_reference[:, None].expand(-1, routed.position.shape[1], -1, -1)
    deformation = stage.memory(
        torch.cat((query, interaction), -1), phase_clock,
        batch["input_mask"], routed.radius, bank, selected,
    )
    # The final contract bypasses deformation on confident rigid routes.
    deformation = torch.where(routed.route[:, None, None, None].eq(0), torch.zeros_like(deformation), deformation)
    future = reconstruct_positions(routed.com, routed.rotation, routed.reference_shape, deformation)
    boundaries = (
        {
            "boundary_point": batch["boundary_point"],
            "boundary_normal": batch["boundary_normal"],
            "boundary_mask": batch["boundary_mask"],
        }
        if all(key in batch for key in (
            "boundary_point", "boundary_normal", "boundary_mask",
        )) else floor_as_boundary(batch["floor_z"])
    )
    projected, projection, minimum = project_soft_nonpenetration(
        future, batch["input_mask"], **boundaries,
    )
    future = torch.where(
        routed.route[:, None, None, None].eq(0), future, projected,
    )
    trajectory = torch.cat((batch["x0"][:, None], batch["x1"][:, None], future), dim=1)
    return trajectory, {
        "p_soft": float(routed.p_soft[0]),
        "route": int(routed.route[0]),
        "route_name": ("rigid" if routed.route[0] == 0 else "soft" if routed.route[0] == 1 else "uncertain"),
        "retrieved_uids": selected[0],
        "causal_peak_future_frame": int(peak[0]),
        "nonpenetration_projection": True,
        "mean_projection_fraction": float(
            (torch.linalg.vector_norm(projection, dim=-1) / routed.radius[:, None]).mean()
        ),
        "minimum_signed_distance": float(minimum.amin()),
    }


def main() -> int:
    args = parser().parse_args()
    if args.rollout < 0:
        raise ValueError("--rollout must be non-negative")
    if args.split == "test" and not args.allow_sealed_test:
        raise ValueError("--split test requires the explicit --allow-sealed-test acknowledgement")
    config = V5Config.from_dict(json.loads(require_file(args.config, "config").read_text()))
    manifest = load_manifest(require_file(args.manifest, "manifest"))
    bank_manifest = load_manifest(require_file(args.bank_manifest, "bank manifest"))
    source = dataset(
        args.dataset.resolve(), manifest, args.split, seed=42,
        allow_sealed_test=args.allow_sealed_test,
    )
    bank_source = dataset(
        args.dataset.resolve(), bank_manifest, "train", seed=42, families=("soft_body",),
    )
    batch = selected_batch(source, args.uid, args.rollout, args.environment)
    device = torch.device(args.device)
    batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
    stage, bank, routing = load_model(args, config, bank_source)
    trajectory, audit = predict(stage, bank, batch, args.split)
    positions = trajectory.cpu().numpy().astype(np.float32, copy=False)
    dt = float(batch["dt"][0].cpu())
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        point_positions=positions,
        times=np.arange(positions.shape[1], dtype=np.float32) * dt,
        point_active=np.broadcast_to(batch["input_mask"][0].cpu().numpy(), positions.shape[:3]).copy(),
    )
    provenance = {
        "format": "render_trajectory_video_direct_input_v1",
        "uid": args.uid,
        "split": args.split,
        "rollout": args.rollout,
        "environment": args.environment,
        "shape": list(positions.shape),
        "dtype": "float32",
        "time_step_s": dt,
        "checkpoint": str(args.checkpoint.resolve()),
        "routing_thresholds": routing,
        "multi_bounce_phase_clock": True,
        **audit,
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"trajectory": str(output), "provenance": str(output.with_suffix(output.suffix + ".json")), **audit}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
