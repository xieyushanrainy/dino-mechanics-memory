#!/usr/bin/env python3
"""Export before/after trajectories for the stable-pose projection, so the
resting poses can be looked at rather than only measured.

Writes two NPZs per rollout in the renderer's `render_trajectory_video_direct_input_v1`
format -- one without the projection, one with -- plus a per-rollout summary of
what the projection actually did (tip angle, first resting frame, support margin
before and after). Rendering is a separate step; this only produces the inputs.

The metric agreeing is necessary but not sufficient: a support margin can fall
while the pose still looks wrong. These files exist to check that.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import build_shared_modules, load_v5_stage
from dino_mechanics_memory.unified_contact_corrector import UnifiedSE3ContactCorrectorV3

from .stable_pose_projection import project_to_stable_pose, trajectory_margin


def selected_batch(source, uid: str, rollout: int, environment: str | None) -> dict:
    matches = [
        index for index, row in enumerate(source.rows)
        if row["uid"] == uid and int(row["rollout"]) == rollout
        and (environment is None or row.get("environment") == environment)
    ]
    if not matches:
        raise ValueError(
            f"uid {uid} rollout {rollout} environment {environment} not in this split"
        )
    return next(iter(DataLoader(source, batch_size=1, sampler=matches, num_workers=0)))


def write_npz(path: Path, positions: np.ndarray, active: np.ndarray,
              dt: float, provenance: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        point_positions=positions,
        times=np.arange(positions.shape[1], dtype=np.float32) * dt,
        point_active=active,
    )
    path.with_suffix(path.suffix + ".json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "global-checkpoint",
                 "linear-checkpoint", "uid", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--rollouts", default="0,2,3")
    parser.add_argument("--environment", default="floor")
    parser.add_argument("--split", default="test",
                        choices=("train", "validation", "test"))
    parser.add_argument("--device", default="mps")
    parser.add_argument(
        "--acknowledge-sealed-test", action="store_true",
        help="required for --split test; inference only, nothing is trained",
    )
    args = parser.parse_args()
    if args.split == "test" and not args.acknowledge_sealed_test:
        raise SystemExit("--split test requires --acknowledge-sealed-test")

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    physical, _ = build_shared_modules(config, device)
    load_v5_stage(physical, args.global_checkpoint, "shared_global", device)
    freeze(physical); physical.eval()
    expert = UnifiedSE3ContactCorrectorV3(
        config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
    ).to(device)
    expert.load_state_dict(torch.load(
        args.linear_checkpoint, map_location=device, weights_only=False,
    )["model"], strict=True)
    expert.eval(); freeze(expert)

    source = dataset(
        args.dataset, manifest, args.split, seed=42,
        allow_sealed_test=args.split == "test",
    )
    root = Path(args.output)
    summary = []

    with torch.inference_mode():
        for rollout in [int(r) for r in args.rollouts.split(",")]:
            batch = selected_batch(source, args.uid, rollout, args.environment)
            batch = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in batch.items()
            }
            boundaries = (
                {k: batch[k] for k in BOUNDARY_KEYS}
                if all(k in batch for k in BOUNDARY_KEYS)
                else floor_as_boundary(batch["floor_z"])
            )
            shape, observed_com, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            base = physical(**model_inputs(batch))
            out = expert(
                base.com, base.rotation, shape, base.physical_hidden,
                batch["input_mask"], radius, observed_com, **boundaries,
            )
            projected = project_to_stable_pose(
                out.position, out.com, out.rotation, shape, radius,
                batch["input_mask"], boundaries["boundary_point"],
                boundaries["boundary_normal"], boundaries["boundary_mask"],
            )
            margin_of = lambda position, com: trajectory_margin(
                position, com, radius, batch["input_mask"],
                boundaries["boundary_point"], boundaries["boundary_normal"],
                boundaries["boundary_mask"],
            )
            before = margin_of(out.position, out.com)
            after = margin_of(projected.position, projected.com)
            dt = float(batch["dt"][0].cpu())
            active = np.broadcast_to(
                batch["input_mask"][0].cpu().numpy(),
                out.position.shape[:3],
            ).copy()
            start = int(projected.first_rest_frame[0])
            common = {
                "format": "render_trajectory_video_direct_input_v1",
                "uid": args.uid, "split": args.split, "rollout": rollout,
                "environment": args.environment,
                "time_step_s": dt,
                "path": "frozen global trunk + selected V3 linear rigid expert",
                "sealed_test_used": args.split == "test",
            }
            folder = root / f"rollout_{rollout:02d}"
            write_npz(
                folder / "without_projection.npz",
                out.position.cpu().numpy().astype(np.float32), active, dt,
                {**common, "stable_pose_projection": False},
            )
            write_npz(
                folder / "with_projection.npz",
                projected.position.cpu().numpy().astype(np.float32), active, dt,
                {**common, "stable_pose_projection": True,
                 "tip_degrees": float(projected.tip_degrees[0]),
                 "first_rest_frame": start},
            )
            write_npz(
                folder / "ground_truth.npz",
                batch["target"][0][None].cpu().numpy().astype(np.float32),
                np.broadcast_to(
                    batch["target_mask"][0].cpu().numpy(),
                    batch["target"].shape[:3],
                ).copy(),
                dt,
                {**common, "source": "solver ground truth"},
            )
            last = slice(max(out.position.shape[1] - 10, 0), None)
            row = {
                "rollout": rollout,
                "corrected": bool(projected.applied[0]),
                "tip_degrees": round(float(projected.tip_degrees[0]), 2),
                "first_rest_frame": start,
                "margin_last10_before": round(float(before[0, last].mean()), 3),
                "margin_last10_after": round(float(after[0, last].mean()), 3),
            }
            summary.append(row)
            print(f"  rollout {rollout}: corrected={row['corrected']} "
                  f"tip={row['tip_degrees']}deg  rest@{start}  "
                  f"margin {row['margin_last10_before']} -> "
                  f"{row['margin_last10_after']}", flush=True)

    (root / "summary.json").write_text(json.dumps(
        {"uid": args.uid, "environment": args.environment,
         "split": args.split, "rollouts": summary}, indent=2) + "\n")
    print(f"\nwrote {root}")


if __name__ == "__main__":
    main()
