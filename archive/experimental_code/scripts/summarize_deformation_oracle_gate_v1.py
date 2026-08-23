from __future__ import annotations

import argparse
import json
from pathlib import Path


def best_row(path: Path) -> dict:
    history = json.loads((path / "history.json").read_text())
    return min(history, key=lambda row: row["validation"])


def summarized(name: str, row: dict) -> dict:
    metrics = row.get("validation_metrics", {})
    return {
        "arm": name,
        "best_epoch": row["epoch"],
        "checkpoint_selection_score": row["validation"],
        "pure_soft_validation_loss": metrics.get("soft_body_deformation"),
        "pure_rigid_validation_loss": metrics.get("rigid_deformation"),
        "elapsed_seconds": row["elapsed_seconds"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.run)
    payload = {
        "contract": "dmm_single0_oracle_gate_v1_comparison",
        "seed": 42,
        "selection_metric": "pure-soft validation loss; rigid branch is exact zero",
        "arms": [
            summarized("lambda_0_shared", best_row(Path(args.baseline_run) / "lambda_0/seed42")),
            summarized("lambda_0p1_shared", best_row(Path(args.baseline_run) / "lambda_0p1/seed42")),
            summarized("oracle_gate_soft_only", best_row(root / "oracle_gate/seed42")),
        ],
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
