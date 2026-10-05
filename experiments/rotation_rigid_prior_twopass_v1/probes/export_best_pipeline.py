#!/usr/bin/env python3
"""Export renderable trajectories from the BEST pipeline we currently have.

THE PIPELINE, EXACTLY AS E29 MEASURED IT
  0. (--pipeline deployed) the frozen global trunk plus the UnifiedSE3ContactCorrectorV3
     rigid expert -- the project's actual deployed stack, 44.6 deg on rigid
     validation. (--pipeline probe) the two-pass rigid-prior trunk alone, which is
     what E24-E33 measured because those needed one trunk held fixed while only the
     head varied. The probe trunk scores ~50.9 and is NOT the better model; use
     `deployed` for anything meant to show what the project produces.
  1. the chosen model predicts centre of mass and rotation
  2. the deterministic non-penetration safeguard seats every frame on the plane
  3. the resting segment is settled ONCE and the result shared by every resting
     frame, so the segment is a single pose                           (E27)
  4. if that pose is still unsupported it gets the momentum-and-noise variant,
     which escapes balanced poses -- stationary points where the height
     gradient vanishes                                                (E29)

WHY ONCE AND NOT PER FRAME
Settling each resting frame independently was the first implementation and it is
wrong. Adjacent frames start from marginally different predicted poses, and because
the energy landscape has several basins a tiny difference sends consecutive frames
into DIFFERENT minima. Measured frame-to-frame rotation change over the resting
window:

    raw prediction      0.23-1.62 deg mean,  0.30-9.34 deg max
    settled per frame   0.80-5.29 deg mean,  5.83-49.24 deg max

The model's own prediction is nearly still; per-frame settling made it 3-10x jumpier
with single-frame jumps up to 49 deg. The support-margin metric never saw this
because it scores each frame independently -- the fault is visible only in motion.

A resting object has ONE pose, so the segment gets one settled pose. Jitter inside
the window is then zero by construction. The remaining discontinuity is the single
step into the window, which `--ramp-frames` eases in over the preceding frames the
same way the discrete stable-pose projection does.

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
from .e37_rest_onset import rest_onset
from .e42_cache_resting import equivariant_summaries, masked_mean
from .e45_mode_classifier import (
    ModeScorer, build_modes, corrected_rotation,
)

from dino_mechanics_memory.staging import freeze
from dino_mechanics_memory.training import build_shared_modules, load_v5_stage
from dino_mechanics_memory.unified_contact_corrector import UnifiedSE3ContactCorrectorV3

from .e15_mixture_head import build
from .e26_endpoint_first import slerp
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


def stable_face_pose(scorer, output, batch, shape, mask, normal, radius_value,
                     anchor, onset, device):
    """The E45 readout: pick a hull support face, apply the minimal rotation.

    Builds the candidate features by calling E45's own `build_modes`, so the
    rendered pipeline cannot drift from the measured one. The synthetic record's
    `truth` is the model's own pose: build_modes uses truth only for the
    training target and the tilt-to-truth column, neither of which is read here,
    while the candidate features and face list are what the scorer needs.
    """
    normal_f = normal.float().cpu()
    step = (batch["x1"][0] - batch["x0"][0]).cpu()
    pooled = masked_mean(output.physical_hidden[0, anchor][None].cpu(),
                         mask[None].cpu())[0]
    extra = equivariant_summaries(shape[0].cpu(), step, mask.cpu(), radius_value)
    back = max(onset - 4, 0)
    rotation_onset = output.rotation[0, onset].cpu()
    rotation_back = output.rotation[0, back].cpu()
    relative = rotation_back.transpose(-1, -2) @ rotation_onset
    axis = torch.stack((relative[2, 1] - relative[1, 2],
                        relative[0, 2] - relative[2, 0],
                        relative[1, 0] - relative[0, 1]))
    angle = ((relative.diagonal().sum() - 1) / 2).clamp(-1.0, 1.0).arccos()
    model_pose = output.rotation[0, anchor].float().cpu()
    record = {
        "feature": torch.cat((pooled, extra, normal_f)).float(),
        "cloud": shape[0][mask].float().cpu(),
        "normal": normal_f,
        "radius": radius_value,
        "com": output.com[0, anchor].float().cpu(),
        "truth": model_pose,
        "model": model_pose,
        "onset": int(onset),
        "up_onset": (rotation_onset @ normal_f).float(),
        "up_back": (rotation_back @ normal_f).float(),
        "spin_axis": (axis / axis.norm().clamp_min(1e-8)).float(),
        "spin_angle": float(angle),
    }
    items = build_modes([record], 10.0, "export")
    if not items:
        return output.rotation[0, anchor].double().cpu()
    item = items[0]
    feature = item["feature"]
    if feature.shape[0] != scorer.body[0].in_features - item["candidate"].shape[1]:
        feature = feature[128:]          # the scorer was trained without the trunk
    with torch.no_grad():
        logits = scorer(feature[None], item["candidate"][None],
                        torch.ones(1, item["candidate"].shape[0], dtype=torch.bool))
    chosen = int(logits[0].argmax())
    return corrected_rotation(output.rotation[0, anchor].double().cpu(),
                              item["normal"].double(), item["up_faces"][chosen])


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "uid", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--checkpoint", help="required for --pipeline probe")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--pipeline", choices=("probe", "deployed"), default="probe",
                        help="deployed: frozen global trunk + V3 rigid expert, the "
                             "project's actual stack. probe: the two-pass trunk "
                             "alone, which E24-E33 measured.")
    parser.add_argument("--global-checkpoint",
                        default="runs/official_rigid_multiboundary_v2/global/seed42/best.pt")
    parser.add_argument("--linear-checkpoint",
                        default="runs/official_rigid_multiboundary_v2/linear_contact/seed42/best.pt")
    parser.add_argument("--rollouts", default="0")
    parser.add_argument("--environment", default="floor")
    parser.add_argument("--split", default="validation",
                        choices=("train", "validation", "test"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rest-window", type=int, default=10)
    parser.add_argument("--correction", choices=("descent", "stable-face"),
                        default="descent",
                        help="descent: seated energy descent (E27/stage D), which "
                        "costs +0.22 deg for 61pp of plausibility. stable-face: "
                        "the E45 readout -- pick a hull support face with the "
                        "trained scorer and apply the MINIMAL rotation onto it, "
                        "which is -1.88 deg and 0% impossible poses.")
    parser.add_argument("--scorer", default="runs/plan_v2/e45_deploy.pt")
    parser.add_argument("--window", choices=("fixed", "derived"), default="fixed",
                        help="fixed: the last --rest-window frames. derived: the "
                        "measured rest onset; E37 found the fixed window holds "
                        "moving frames in 45%% of episodes.")
    parser.add_argument("--settle-mode", choices=("once", "per-frame", "offset"),
                        default="once",
                        help="once: one settled pose for the whole resting "
                             "segment (zero jitter by construction -- but DEADER "
                             "than the truth, which keeps drifting 0.1-0.6 deg per "
                             "frame, so it reads as an unnatural freeze). "
                             "per-frame: the original, which basin-hops between "
                             "adjacent frames by up to 49 deg. offset: apply the "
                             "SAME delta rotation to every resting frame, so the "
                             "correction lands but the model's own micro-motion "
                             "survives.")
    parser.add_argument("--ramp-frames", type=int, default=5,
                        help="ease the correction in over this many frames before "
                             "rest onset, as the discrete projection does; 0 to "
                             "step straight into it")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--acknowledge-sealed-test", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.acknowledge_sealed_test:
        raise SystemExit("--split test requires --acknowledge-sealed-test")

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    seed_all(args.seed)
    expert = None
    if args.pipeline == "deployed":
        model, _ = build_shared_modules(config, device)
        load_v5_stage(model, args.global_checkpoint, "shared_global", device)
        freeze(model); model.eval()
        expert = UnifiedSE3ContactCorrectorV3(
            config.model.hidden_dim, boundary_top_k=config.model.boundary_top_k,
        ).to(device)
        expert.load_state_dict(torch.load(
            args.linear_checkpoint, map_location=device, weights_only=False,
        )["model"], strict=True)
        expert.eval(); freeze(expert)
    else:
        state = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = build(config, device, int(state.get("heads", 1)),
                      config.model.blocks, "kabsch")
        model.load_state_dict(state["model"], strict=True)
        model.gradient_checkpointing = False
        model.eval()

    scorer = None
    if args.correction == "stable-face":
        blob = torch.load(args.scorer, map_location=device, weights_only=False)
        scorer = ModeScorer(blob["feature_dim"], blob["candidate_dim"],
                            blob["hidden"]).to(device)
        scorer.load_state_dict(blob["model"], strict=True)
        scorer.eval()
        print(f"  stable-face scorer from {args.scorer} "
              f"(validation error {blob['best']['error']:.2f} deg)")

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
            if expert is not None:
                # The deployed stack: the expert refines the frozen trunk's pose
                # using the boundary graph, exactly as evaluate_projection does.
                shape_e, observed_com, radius_e = centered_reference(
                    batch["x1"], batch["input_mask"],
                )
                boundaries_e = (
                    {k: batch[k] for k in BOUNDARY_KEYS}
                    if all(k in batch for k in BOUNDARY_KEYS)
                    else floor_as_boundary(batch["floor_z"])
                )
                output = expert(
                    output.com, output.rotation, shape_e, output.physical_hidden,
                    batch["input_mask"], radius_e, observed_com, **boundaries_e,
                )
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
        if args.window == "derived":
            onset_measured = rest_onset(
                targets.rotation[0].cpu(), targets.com[0].cpu(),
                float(targets.radius[0]), torch.as_tensor(valid), 1.0, 0.01,
            )
            window[onset_measured:] = True
        else:
            window[max(frames - args.rest_window, 0):] = True
        rest = np.nonzero(valid & window)[0]

        best_rotation = output.rotation.clone().double()
        kicked = 0
        if args.settle_mode == "per-frame":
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
        else:
            # Settle the LAST resting frame -- the object's final state -- and give
            # that one pose to the whole segment.
            anchor = int(rest[-1])
            start = output.rotation[0, anchor].double()
            if scorer is not None:
                refined = stable_face_pose(
                    scorer, output, batch, shape, mask, normal, radius_value,
                    anchor, int(rest[0]), device,
                )
            else:
                refined = settle(cloud, start, None, normal, None,
                                 steps=args.steps, rate=args.rate)
                if margin_at(refined, base_com[anchor].double()) > 0:
                    refined = settle(cloud, start, None, normal, None,
                                     steps=args.steps, rate=args.rate,
                                     momentum=0.9, temperature=0.05)
                    kicked = 1
            if args.settle_mode == "offset":
                # One correction, applied as a rigid delta rather than a
                # replacement: R_new(t) = R(t) @ (R(anchor)^T @ refined). At the
                # anchor this is exactly `refined`, and every other resting frame
                # keeps its own frame-to-frame motion.
                delta = output.rotation[0, anchor].double().transpose(-1, -2) @ refined
                for frame in rest:
                    best_rotation[0, frame] = (
                        output.rotation[0, frame].double() @ delta
                    )
            else:
                for frame in rest:
                    best_rotation[0, frame] = refined
            # Ease into it over the frames before rest, so the trajectory does not
            # step. Geodesic interpolation from each frame's own predicted pose to
            # the settled one, which leaves the bounce phase itself untouched at
            # fraction 0.
            if args.ramp_frames > 0:
                onset = int(rest[0])
                # In offset mode the first resting frame is R(onset) @ delta, not
                # `refined` (which is the ANCHOR's corrected pose). Ramping toward
                # `refined` therefore leaves a step at the boundary -- measured at
                # 4.74 deg, worse than the baseline's own 1.05 deg jitter.
                target = best_rotation[0, onset].clone()
                span = [f for f in range(max(onset - args.ramp_frames, 0), onset)
                        if valid[f]]
                # Reach the settled pose ON the last ramp frame, so the step into
                # the resting window is zero. An earlier version used
                # (index+1)/(len+1), which stopped at 5/6 and left ~17% of the
                # correction -- 8.1 deg on a 48 deg correction -- as a single jump
                # at the boundary.
                for index, frame in enumerate(span):
                    fraction = (index + 1) / len(span)
                    path = slerp(output.rotation[0, frame].cpu().numpy(),
                                 target.cpu().numpy(), np.array([fraction]))
                    best_rotation[0, frame] = torch.as_tensor(
                        path[0], dtype=best_rotation.dtype,
                    )
        with torch.no_grad():
            best_com, best_position, _ = seat(
                output.com, best_rotation.float(), shape, batch["input_mask"],
                boundaries, normal_all, frames,
            )

        # --- what changed, on the metrics the claim rests on ---------------
        def jitter(rotation):
            """Frame-to-frame rotation change, in degrees, over the resting window
            AND the step into it.

            Measuring only inside the window hides the boundary: an early version
            of the ramp left 8.1 deg in that single step while reading 0.08 deg
            within the window. A settled trajectory should be smooth across both.
            """
            frames_ = list(rest)
            if frames_ and frames_[0] > 0:
                frames_ = [frames_[0] - 1] + frames_   # include the step in
            if len(frames_) < 2:
                return 0.0, 0.0
            steps_ = [
                float(rotation_geodesic(
                    rotation[0, a].float()[None], rotation[0, b].float()[None],
                ) * DEG)
                for a, b in zip(frames_[:-1], frames_[1:])
            ]
            return float(np.mean(steps_)), float(np.max(steps_))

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

        # The ramp rewrites frames OUTSIDE the resting window, and E29 measured that
        # correcting during contact costs accuracy. Report the error on exactly
        # those frames, for the raw model and after the ramp, so the trade is
        # visible rather than hidden by a metric that only looks at rest.
        ramp_zone = [f for f in range(max(int(rest[0]) - args.ramp_frames, 0),
                                      int(rest[0])) if valid[f]]
        def zone_error(rotation):
            if not ramp_zone:
                return float("nan")
            return float(np.mean([
                float(rotation_geodesic(rotation[0, f].float()[None],
                                        targets.rotation[0, f][None]) * DEG)
                for f in ramp_zone
            ]))
        zone_before = zone_error(output.rotation)
        zone_after = zone_error(best_rotation.float())
        jitter_before = jitter(output.rotation)
        jitter_after = jitter(best_rotation.float())

        dt = float(batch["dt"][0].cpu())
        point_active = np.broadcast_to(mask_np, (1, frames, len(mask_np))).copy()
        common = {
            "format": "render_trajectory_video_direct_input_v1",
            "uid": args.uid, "split": args.split, "rollout": rollout,
            "environment": args.environment, "time_step_s": dt,
            "model": ("deployed: frozen global trunk + V3 rigid expert"
                      if args.pipeline == "deployed"
                      else "probe: rotation_rigid_prior_twopass (K=1)"),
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
            "settle_mode": args.settle_mode,
            "jitter_mean_before": round(jitter_before[0], 3),
            "jitter_max_before": round(jitter_before[1], 3),
            "jitter_mean_after": round(jitter_after[0], 3),
            "jitter_max_after": round(jitter_after[1], 3),
            "ramp_frames": args.ramp_frames,
            "ramp_zone_frames": len(ramp_zone),
            "ramp_zone_error_before": round(zone_before, 2),
            "ramp_zone_error_after": round(zone_after, 2),
        }
        summary.append(row)
        print(f"  rollout {rollout}: unstable {before[0]:.0%} -> {after[0]:.0%}, "
              f"margin {before[1]:+.3f} -> {after[1]:+.3f}, "
              f"error {before[2]:.1f}° -> {after[2]:.1f}° | "
              f"jitter {jitter_before[1]:.2f}° -> {jitter_after[1]:.2f}° max | "
              f"ramp zone {zone_before:.1f}° -> {zone_after:.1f}° "
              f"({kicked} kick)", flush=True)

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
