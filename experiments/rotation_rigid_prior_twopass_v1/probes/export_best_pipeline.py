#!/usr/bin/env python3
"""Export renderable trajectories from the BEST pipeline we currently have.

THE PIPELINE, EXACTLY AS E29 MEASURED IT
  1. the two-pass rigid-prior trunk predicts centre of mass and rotation
  2. the deterministic non-penetration safeguard seats every frame on the plane
  3. at RESTING frames only, the pose rolls downhill on seated centre-of-mass
     height until it reaches a physical minimum                       (E27)
  4. any resting frame still unsupported gets the momentum-and-noise variant,
     which escapes balanced poses -- stationary points where the height
     gradient vanishes                                                (E29)

On 104 validation episodes this takes physically impossible resting poses from
69% to 0% while rotation error FALLS 1.63 deg. Step 3 is deliberately restricted
to rest: applied to every contact frame it makes error worse by 1.45 deg, because
mid-bounce an object genuinely is not at an energy minimum.

WHAT THIS WRITES
Three NPZs per rollout in the renderer's `render_trajectory_video_direct_input_v1`
format, so the same trajectory can be looked at rather than only measured:

  metadata.json     collider block, so the renderer draws the floor the object is
                    resting on -- without it a balanced pose has nothing to look
                    balanced against
  baseline.npz      the trunk's raw prediction, non-penetration only
  best.npz          the full pipeline above
  ground_truth.npz  the solver's own trajectory

Rendering is a separate step. A falling support margin is necessary but not
sufficient -- a pose can score better and still look wrong -- which is the whole
reason these files exist.

Sealed test is refused without an explicit acknowledgement, and nothing is trained.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import GaussianContactRigidCorrector
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from experiments.angular_contact_expert_v1.support_polygon import frame_margin

from .e15_mixture_head import build
from .e27_energy_refine import settle

DEG = 180.0 / math.pi


def selected_batch(source, uid: str, rollout: int, environment: str | None) -> dict:
    matches = [
        index for index, row in enumerate(source.rows)
        if row["uid"] == uid and int(row["rollout"]) == rollout
        and (environment is None or row.get("environment") == environment)
    ]
    if not matches:
        raise ValueError(f"{uid} rollout {rollout} ({environment}) not in this split")
    return next(iter(DataLoader(source, batch_size=1, sampler=matches, num_workers=0)))


def write_npz(path: Path, positions, active, dt: float, provenance: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, point_positions=positions.astype(np.float32),
        times=np.arange(positions.shape[1], dtype=np.float32) * dt,
        point_active=active,
    )
    path.with_suffix(path.suffix + ".json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )


def seat(com, rotation, shape, point_mask, boundaries, normal, frames):
    """Deployed non-penetration safeguard, applied to a whole trajectory."""
    return GaussianContactRigidCorrector._project(
        com[0], rotation[0], shape[0][None].expand(frames, -1, -1),
        point_mask[0][None].expand(frames, -1),
        boundaries["boundary_point"][0][None].expand(frames, -1, -1),
        normal[0][None].expand(frames, -1, -1),
        boundaries["boundary_mask"][0][None].expand(frames, -1),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "checkpoint", "uid", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--rollouts", default="0")
    parser.add_argument("--environment", default="floor")
    parser.add_argument("--split", default="validation",
                        choices=("train", "validation", "test"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rest-window", type=int, default=10)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--acknowledge-sealed-test", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.acknowledge_sealed_test:
        raise SystemExit("--split test requires --acknowledge-sealed-test")

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    seed_all(args.seed)
    model = build(config, device, int(state.get("heads", 1)),
                  config.model.blocks, "kabsch")
    model.load_state_dict(state["model"], strict=True)
    model.gradient_checkpointing = False
    model.eval()

    source = dataset(args.dataset, manifest, args.split, families=("rigid",),
                     seed=args.seed,
                     allow_sealed_test=args.split == "test")
    root = Path(args.output)
    summary = []

    for rollout in [int(r) for r in args.rollouts.split(",")]:
        batch = selected_batch(source, args.uid, rollout, args.environment)
        batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
        boundaries = (
            {k: batch[k] for k in BOUNDARY_KEYS}
            if all(k in batch for k in BOUNDARY_KEYS)
            else floor_as_boundary(batch["floor_z"])
        )
        normal_all = F.normalize(boundaries["boundary_normal"], dim=-1, eps=1e-8)
        shape, _, radius = centered_reference(batch["x1"], batch["input_mask"])
        frames = output.rotation.shape[1]
        valid = (targets.valid_rotation
                 & batch["target_mask"].any(2))[0].cpu().numpy()

        # --- arm 1: baseline, non-penetration only -------------------------
        with torch.no_grad():
            base_com, base_position, _ = seat(
                output.com, output.rotation, shape, batch["input_mask"],
                boundaries, normal_all, frames,
            )

        # --- arm 2: the full pipeline --------------------------------------
        mask = batch["input_mask"][0]
        cloud = shape[0][mask].double()
        normal = normal_all[0, 0].double()
        mask_np = mask.cpu().numpy().astype(bool)
        cloud_np = torch.as_tensor(shape[0].cpu().numpy()).double()
        radius_value = float(radius[0])

        def margin_at(rotation, com):
            position = (com[None] + cloud_np @ rotation).numpy()
            return frame_margin(position, com.numpy(), mask_np,
                                normal.numpy(), radius_value)[0]

        window = np.zeros(frames, dtype=bool)
        window[max(frames - args.rest_window, 0):] = True
        rest = np.nonzero(valid & window)[0]

        best_rotation = output.rotation.clone().double()
        kicked = 0
        for frame in rest:
            start = output.rotation[0, frame].double()
            refined = settle(cloud, start, None, normal, None,
                             steps=args.steps, rate=args.rate)
            if margin_at(refined, base_com[frame].double()) > 0:
                refined = settle(cloud, start, None, normal, None,
                                 steps=args.steps, rate=args.rate,
                                 momentum=0.9, temperature=0.05)
                kicked += 1
            best_rotation[0, frame] = refined
        with torch.no_grad():
            best_com, best_position, _ = seat(
                output.com, best_rotation.float(), shape, batch["input_mask"],
                boundaries, normal_all, frames,
            )

        # --- what changed, on the metrics the claim rests on ---------------
        def report(rotation, com):
            margins = [margin_at(rotation[0, f].double(), com[f].double())
                       for f in rest]
            errors = [float(rotation_geodesic(
                rotation[0, f].float()[None], targets.rotation[0, f][None],
            ) * DEG) for f in rest]
            return (float(np.mean(np.array(margins) > 0)),
                    float(np.mean(margins)), float(np.mean(errors)))

        before = report(output.rotation, base_com)
        after = report(best_rotation.float(), best_com)

        dt = float(batch["dt"][0].cpu())
        point_active = np.broadcast_to(mask_np, (1, frames, len(mask_np))).copy()
        common = {
            "format": "render_trajectory_video_direct_input_v1",
            "uid": args.uid, "split": args.split, "rollout": rollout,
            "environment": args.environment, "time_step_s": dt,
            "model": "rotation_rigid_prior_twopass (K=1)",
            "sealed_test_used": args.split == "test",
        }
        folder = root / f"rollout_{rollout:02d}"

        # Collider metadata for the renderer. The floor is what makes an
        # impossible resting pose legible: without a plane to rest on, a body
        # balanced on one corner just looks like a body at an angle. Box scenes
        # additionally get their six-plane container drawn.
        active = boundaries["boundary_mask"][0].cpu().numpy().astype(bool)
        points = boundaries["boundary_point"][0].cpu().numpy()[active]
        floor_z = float(batch["floor_z"][0].cpu()) if "floor_z" in batch else 0.0
        conditions = {"floor_z_m": floor_z}
        if active.sum() > 1:
            lower = points.min(0).tolist()
            upper = points.max(0).tolist()
            if all(hi > lo for lo, hi in zip(lower, upper)):
                conditions["normalization_cube_is_physical_container"] = True
                conditions["normalization_cube_bounds_m"] = {
                    "lower": lower, "upper": upper,
                }
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "metadata.json").write_text(json.dumps({
            "boundary_conditions": conditions,
            "frames_per_second": round(1.0 / max(dt, 1e-9), 4),
        }, indent=2) + "\n")

        write_npz(folder / "baseline.npz", base_position[None].cpu().numpy(),
                  point_active, dt, {**common, "pipeline": "non-penetration only"})
        write_npz(folder / "best.npz", best_position[None].cpu().numpy(),
                  point_active, dt,
                  {**common,
                   "pipeline": "non-penetration + seated descent + noise-kick",
                   "rest_frames": [int(f) for f in rest],
                   "frames_needing_kick": kicked})
        write_npz(folder / "ground_truth.npz",
                  batch["target"][0][None].cpu().numpy(),
                  np.broadcast_to(batch["target_mask"][0].cpu().numpy(),
                                  batch["target"].shape[:3]).copy(),
                  dt, {**common, "source": "solver ground truth"})

        row = {
            "rollout": rollout, "rest_frames": len(rest),
            "frames_needing_kick": kicked,
            "unstable_before": round(before[0], 3),
            "unstable_after": round(after[0], 3),
            "margin_before": round(before[1], 3),
            "margin_after": round(after[1], 3),
            "rotation_error_before": round(before[2], 2),
            "rotation_error_after": round(after[2], 2),
        }
        summary.append(row)
        print(f"  rollout {rollout}: unstable {before[0]:.0%} -> {after[0]:.0%}, "
              f"margin {before[1]:+.3f} -> {after[1]:+.3f}, "
              f"error {before[2]:.1f}° -> {after[2]:.1f}° "
              f"({kicked} frame(s) needed the kick)", flush=True)

    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps({
        "uid": args.uid, "split": args.split, "environment": args.environment,
        "pipeline": "twopass trunk -> non-penetration -> seated descent -> kick",
        "rest_window": args.rest_window,
        "rollouts": summary, "sealed_test_used": args.split == "test",
    }, indent=2) + "\n")
    print(f"\n  wrote {root}/summary.json")


if __name__ == "__main__":
    main()
