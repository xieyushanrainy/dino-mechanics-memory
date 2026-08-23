import json
import subprocess
import sys
from pathlib import Path


UIDS = ["a", "b", "c", "d"]


def test_compute_matched_summary_reports_each_uid(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    metrics = {
        f"uid_{uid}_deformation": loss
        for uid, loss in zip(UIDS, (0.02, 0.2, 0.6, 0.08))
    }
    (run / "history.json").write_text(json.dumps([{
        "epoch": 7,
        "validation": 0.225,
        "validation_metrics": metrics,
    }]))
    uid_file = tmp_path / "uids.json"
    uid_file.write_text(json.dumps({"uids": UIDS}))
    output = tmp_path / "summary.json"
    script = Path(__file__).resolve().parents[1] / "scripts/summarize_deformation_micro_overfit4_compute_matched_v1.py"

    subprocess.run([
        sys.executable, str(script), "--run", str(run), "--uids", str(uid_file),
        "--output", str(output),
    ], check=True, capture_output=True, text=True)

    payload = json.loads(output.read_text())
    assert payload["best_epoch"] == 7
    assert payload["worst_uid_memorization_loss"] == 0.6
    assert payload["per_uid"]["a"]["decision"] == "decoder_can_memorize"
    assert payload["per_uid"]["c"]["decision"] == "decoder_or_representation_failure"
