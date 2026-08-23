from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    history = json.loads((Path(args.run) / "history.json").read_text())
    best = min(history, key=lambda row: row["validation"])
    payload = {
        "contract": "dmm_deformation_micro_overfit4_v1_summary",
        "selection": "same four rollout-zero samples used for optimization and evaluation",
        "best_epoch": best["epoch"],
        "memorization_loss": best["validation"],
        "train_soft_loss": best.get("train_metrics", {}).get("soft_body_deformation"),
        "evaluation_soft_loss": best.get("validation_metrics", {}).get("soft_body_deformation"),
        "decision": (
            "decoder_can_memorize"
            if best["validation"] < 0.1 else
            "partial_memorization" if best["validation"] < 0.5 else
            "decoder_or_loss_failure"
        ),
        "sealed_test_used": false,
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
