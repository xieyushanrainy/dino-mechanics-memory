from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    history = json.loads((args.run / "train/seed42/history.json").read_text())
    panels = json.loads((args.run / "retrieval_panels.json").read_text())
    hard = json.loads((args.run / "hard_quartile_uids.json").read_text())
    best = min(history, key=lambda row: row["validation"])
    payload = {
        "contract": "dmm_deformation_soft_uid_balanced_hardq_v1_summary",
        "best_epoch": best["epoch"],
        "soft_validation_loss": best["validation"],
        "validation_uid_summary": best.get("validation_uid_summary"),
        "sampling": {
            "draws_per_epoch": 320,
            "uniform_base_draws": 256,
            "hard_quartile_draws": 64,
            "hard_uid_count": len(hard["uids"]),
            "hard_uid_source": hard["source_checkpoint"],
        },
        "retrieval_panels": {
            name: value["summary"]
            for name, value in panels["panels"].items()
        },
        "interpretation_key": {
            "self_good_leave_one_out_bad": "retrieval_or_cross_object_transfer_bottleneck",
            "self_and_leave_one_out_good_validation_bad": "coverage_or_validation_domain_shift",
            "self_bad": "training_or_representation_bottleneck",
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
