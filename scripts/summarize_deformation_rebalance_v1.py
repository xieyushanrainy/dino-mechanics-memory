from __future__ import annotations

import argparse
import json
from pathlib import Path


ARMS = ("lambda_0", "lambda_0p1", "lambda_0p25")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize Single-0 cohort-loss arms")
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.run)
    rows = []
    for arm in ARMS:
        history = json.loads((root / arm / "seed42" / "history.json").read_text())
        best = min(history, key=lambda row: row["validation"])
        metrics = best.get("validation_metrics", {})
        rows.append({
            "arm": arm,
            "rigid_deformation_weight": {
                "lambda_0": 0.0, "lambda_0p1": 0.1, "lambda_0p25": 0.25,
            }[arm],
            "best_epoch": best["epoch"],
            "checkpoint_selection_score": best["validation"],
            "pure_soft_validation_loss": metrics.get("soft_body_deformation"),
            "pure_rigid_validation_loss": metrics.get("rigid_deformation"),
            "elapsed_seconds": best["elapsed_seconds"],
        })
    payload = {
        "contract": "dmm_single0_rebalanced_v1_comparison",
        "seed": 42,
        "selection_metric": "pure_soft_validation_loss + lambda * pure_rigid_validation_loss",
        "arms": rows,
        "sealed_test_used": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(output)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
