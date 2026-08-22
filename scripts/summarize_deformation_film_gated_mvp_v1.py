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

    history = json.loads((args.run / "train/seed42/history.json").read_text())
    panels = json.loads((args.run / "retrieval_panels.json").read_text())
    baseline = json.loads((args.baseline / "retrieval_panels.json").read_text())
    best = min(history, key=lambda row: row["validation"])
    current_panels = {
        name: value["summary"] for name, value in panels["panels"].items()
    }
    baseline_panels = {
        name: value["summary"] for name, value in baseline["panels"].items()
    }
    validation = current_panels["validation_normal"]
    payload = {
        "contract": "dmm_deformation_film_gated_mvp_v1_summary",
        "best_epoch": best["epoch"],
        "soft_validation_loss": best["validation"],
        "validation_uid_summary": best.get("validation_uid_summary"),
        "validation_source_sensitivity": best.get("validation_metrics", {}).get(
            "source_sensitivity"
        ),
        "validation_counterfactual_rank": best.get("validation_metrics", {}).get(
            "counterfactual_rank"
        ),
        "retrieval_panels": current_panels,
        "baseline_retrieval_panels": baseline_panels,
        "mvp_targets": {
            "mean_source_sensitivity_at_least": 0.05,
            "top3_better_than_bottom3_majority": (
                validation.get("top3_better_uid_count", 0)
                > validation["uid_count"] / 2
            ),
            "validation_amplitude_above_baseline": (
                validation["mean_uid_amplitude_fraction"]
                > baseline_panels["validation_normal"]["mean_uid_amplitude_fraction"]
            ),
            "validation_loss_below_baseline": (
                validation["mean_uid_loss"]
                < baseline_panels["validation_normal"]["mean_uid_loss"]
            ),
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
