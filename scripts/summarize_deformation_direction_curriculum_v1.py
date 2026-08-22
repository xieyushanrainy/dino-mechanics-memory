#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def checkpoint_summary(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False)
    metrics = state["validation_metrics"]
    return {
        "checkpoint": str(path),
        "validation_composite": state["validation"],
        "selection_key": state.get("checkpoint_selection_key"),
        "constraints_feasible": state.get("checkpoint_constraints_feasible"),
        "soft_vector_loss": metrics.get("soft_body_deformation"),
        "soft_amplitude_fraction": metrics.get("soft_amplitude_fraction"),
        "soft_direction_cosine": metrics.get("soft_direction_cosine"),
        "soft_amplitude_floor_penalty": metrics.get("soft_amplitude_floor_penalty"),
        "rigid_deformation_loss": metrics.get("rigid_deformation"),
        "validation_uid_summary": state.get("validation_uid_summary"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stage1 = checkpoint_summary(args.run / "stage1_direction/seed42/best.pt")
    stage2 = checkpoint_summary(args.run / "stage2_vector_refine/seed42/best.pt")
    baseline = json.loads((args.baseline / "summary.json").read_text())
    panels = json.loads((args.run / "retrieval_panels.json").read_text())
    payload = {
        "contract": "dmm_deformation_direction_curriculum_v1_summary",
        "architecture": "unchanged_memory_first_decoder_with_oracle_rigid_bypass",
        "stage1_initialization": "fresh_deformation_decoder_from_frozen_official_rigid_path",
        "stage1_direction": stage1,
        "stage2_vector_refine": stage2,
        "anti_collapse_baseline": {
            "soft_vector_loss": baseline["soft_vector_loss"],
            "soft_amplitude_fraction": baseline["soft_amplitude_fraction"],
            "soft_direction_cosine": baseline["soft_direction_cosine"],
        },
        "retrieval_panel": panels["panels"]["validation_normal"]["summary"],
        "promotion": {
            "constraints_feasible": bool(stage2["constraints_feasible"]),
            "amplitude_at_least_0p4": stage2["soft_amplitude_fraction"] >= .4,
            "cosine_at_least_0p35": stage2["soft_direction_cosine"] >= .35,
            "vector_better_than_anticollapse": stage2["soft_vector_loss"] < baseline["soft_vector_loss"],
            "rigid_branch_exact_zero": stage2["rigid_deformation_loss"] < 1e-8,
        },
        "sealed_test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
