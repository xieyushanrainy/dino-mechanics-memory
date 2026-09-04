#!/usr/bin/env python3
"""Export a frozen solver rollout as renderer-ready points.

The output NPZ uses the same contract as
``export_material_routed_deformation_trajectory.py`` so the identical renderer
invocation produces a ground-truth video that can be compared frame for frame
with the prediction: ``point_positions`` is float32 with shape
``[rollout, frame, point, 3]`` and ``times`` has one value per frame.

This reads the frozen dataset only.  No model is loaded and nothing is
inferred, so it carries no sealed-test acknowledgement: rendering solver output
is not evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/manifests/rigid_multiboundary_v2.json"


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", required=True, type=Path)
    value.add_argument("--uid", required=True)
    value.add_argument("--environment", required=True, help="Manifest environment, for example floor or box")
    value.add_argument("--rollout", type=int, default=0)
    value.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    value.add_argument("--output", required=True, type=Path)
    value.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return value


def require_file(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def main() -> int:
    args = parser().parse_args()
    if args.rollout < 0:
        raise ValueError("--rollout must be non-negative")
    manifest = json.loads(require_file(args.manifest, "manifest").read_text())
    rows = [row for row in manifest["splits"][args.split] if row["uid"] == args.uid]
    if not rows:
        raise ValueError(f"UID {args.uid!r} is not in the {args.split} split")
    environment = rows[0]["environments"].get(args.environment)
    if environment is None:
        raise ValueError(f"UID {args.uid!r} has no {args.environment!r} environment")
    if args.rollout not in environment["retained_rollouts"]:
        raise ValueError(f"rollout {args.rollout} is not retained for this environment")
    dataset = args.dataset.resolve()
    sample = require_file(dataset / environment["source_root"] / environment["sample"], "sample")
    metadata = json.loads(
        require_file(dataset / environment["source_root"] / environment["metadata"], "metadata").read_text()
    )
    with np.load(sample, allow_pickle=False) as loaded:
        trajectory = loaded["trajectory_positions_m"]
        active = loaded["point_active"]
    if not 0 <= args.rollout < len(trajectory):
        raise ValueError(f"rollout {args.rollout} is outside 0..{len(trajectory) - 1}")
    positions = trajectory[args.rollout][None].astype(np.float32, copy=False)
    dt = float(metadata["time"]["time_step_s"])
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        point_positions=positions,
        times=np.arange(positions.shape[1], dtype=np.float32) * dt,
        point_active=active[args.rollout][None].astype(bool, copy=False),
    )
    provenance = {
        "format": "render_trajectory_video_direct_input_v1",
        "content": "frozen_solver_ground_truth",
        "uid": args.uid,
        "split": args.split,
        "rollout": args.rollout,
        "environment": args.environment,
        "shape": list(positions.shape),
        "dtype": "float32",
        "time_step_s": dt,
        "source_root": environment["source_root"],
        "sample": str(sample),
        "sample_sha256": environment["sample_sha256"],
        "solver_route": metadata["simulation"]["solver_route"],
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"trajectory": str(output), **provenance}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
