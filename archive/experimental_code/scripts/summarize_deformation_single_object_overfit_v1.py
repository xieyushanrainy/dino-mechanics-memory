from __future__ import annotations

import argparse
import json
from pathlib import Path


ARMS = {
    "known_good_88aade": "88aade98f9ff405bbd423dfeb5f5dba3",
    "failure_probe_fca967": "fca96798057a4d949abee3631cf39365",
}


def classify(loss: float) -> str:
    if loss < 0.1:
        return "decoder_can_memorize"
    if loss < 0.5:
        return "partial_memorization"
    return "decoder_or_representation_failure"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.run)
    arms = {}
    for arm, uid in ARMS.items():
        history = json.loads((root / arm / "seed42" / "history.json").read_text())
        best = min(history, key=lambda row: row["validation"])
        arms[arm] = {
            "uid": uid,
            "best_epoch": best["epoch"],
            "memorization_loss": best["validation"],
            "train_soft_loss": best.get("train_metrics", {}).get("soft_body_deformation"),
            "evaluation_soft_loss": best.get("validation_metrics", {}).get("soft_body_deformation"),
            "decision": classify(best["validation"]),
        }
    good = arms["known_good_88aade"]["memorization_loss"]
    probe = arms["failure_probe_fca967"]["memorization_loss"]
    payload = {
        "contract": "dmm_deformation_single_object_overfit_v1_summary",
        "selection": "same rollout-zero query sample used for optimization and evaluation in each arm",
        "bank_policy": "shared frozen four-object Single-0 bank with forced self UID triplicate retrieval",
        "arms": arms,
        "diagnostic": (
            "control_not_fully_memorized_experiment_inconclusive"
            if good >= 0.1 else
            "cross_object_interference_supported"
            if probe < 0.1 else
            "probe_representation_or_optimization_limitation"
        ),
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
