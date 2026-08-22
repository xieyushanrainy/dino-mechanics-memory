from __future__ import annotations

import argparse
import json
from pathlib import Path


def classify(loss: float) -> str:
    if loss < 0.1:
        return "decoder_can_memorize"
    if loss < 0.5:
        return "partial_memorization"
    return "decoder_or_representation_failure"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--uids", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    history = json.loads((Path(args.run) / "history.json").read_text())
    uid_payload = json.loads(Path(args.uids).read_text())
    uids = uid_payload["uids"] if isinstance(uid_payload, dict) else uid_payload
    best = min(history, key=lambda row: row["validation"])
    validation_metrics = best.get("validation_metrics", {})
    per_uid = {}
    for uid in uids:
        loss = validation_metrics.get(f"uid_{uid}_deformation")
        if loss is None:
            raise ValueError(f"best epoch has no validation metric for UID {uid}")
        per_uid[uid] = {"memorization_loss": loss, "decision": classify(loss)}

    losses = [row["memorization_loss"] for row in per_uid.values()]
    payload = {
        "contract": "dmm_deformation_micro_overfit4_compute_matched_v1_summary",
        "selection": "same four rollout-zero samples used for optimization and evaluation",
        "exposure_policy": "64 balanced draws per epoch; 16 draws per UID; one of each UID per four-sample optimizer accumulation",
        "best_epoch": best["epoch"],
        "mean_memorization_loss": best["validation"],
        "worst_uid_memorization_loss": max(losses),
        "per_uid": per_uid,
        "decision": classify(best["validation"]),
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
