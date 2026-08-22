from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    history = json.loads((args.run / "oracle_anticollapse/seed42/history.json").read_text())
    panels = json.loads((args.run / "retrieval_panels.json").read_text())
    baseline = json.loads((args.baseline / "comparison.json").read_text())
    best = min(history, key=lambda row: row["validation"])
    metrics = best.get("validation_metrics", {})
    baseline_oracle = next(
        row for row in baseline["arms"] if row["arm"] == "oracle_gate_soft_only"
    )
    soft_panel = panels["panels"]["validation_normal"]["summary"]
    payload = {
        "contract": "dmm_deformation_oracle_anticollapse_v1_summary",
        "best_epoch": best["epoch"],
        "checkpoint_selection_composite": best["validation"],
        "soft_vector_loss": metrics.get("soft_body_deformation"),
        "soft_amplitude_loss": metrics.get("soft_amplitude_loss"),
        "soft_direction_loss": metrics.get("soft_direction_loss"),
        "soft_amplitude_fraction": metrics.get("soft_amplitude_fraction"),
        "soft_direction_cosine": metrics.get("soft_direction_cosine"),
        "rigid_deformation_loss": metrics.get("rigid_deformation"),
        "validation_uid_summary": best.get("validation_uid_summary"),
        "retrieval_panel": soft_panel,
        "baseline_soft_vector_loss": baseline_oracle["pure_soft_validation_loss"],
        "success_criteria": {
            "soft_amplitude_fraction_at_least_0p5": (
                metrics.get("soft_amplitude_fraction", 0) >= 0.5
            ),
            "near_zero_soft_uid_fraction_below_0p1": (
                soft_panel["near_zero_uid_count"] / soft_panel["uid_count"] < 0.1
            ),
            "soft_direction_cosine_at_least_0p5": (
                metrics.get("soft_direction_cosine", -1) >= 0.5
            ),
            "rigid_branch_exact_zero": metrics.get("rigid_deformation", 1) < 1e-8,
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
