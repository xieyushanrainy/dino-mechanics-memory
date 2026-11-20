#!/usr/bin/env python3
"""E29: the two plausibility fixes under ONE metric, plus descent beyond rest.

WHY THIS EXISTS
Two things now claim to fix physically impossible resting poses, and their
published numbers are not comparable:

  discrete stable-pose projection   unstable rest 0.4661 -> 0.2865
  seated energy descent (E27)       unstable rest 0.6856 -> 0.0481

Those two baselines, 0.4661 and 0.6856, are THE SAME MODEL's unstable rate. A
22-point gap between them is methodology: a different margin definition (the
exporter's summary straddles the replacement of its broken `support_margin`
surrogate with the hull-based one), a different resting-frame rule, and a
different episode pool. So "0.048 beats 0.287" is not a claim the evidence
supports yet, and this is the number that goes in the thesis as "we solved the
impossible resting poses".

This probe puts both through one margin function, one pool, one window, one
averaging rule, and reports ROTATION ERROR for each -- which matters, because the
projection's tie-breaks have picked visibly wrong directions (the `01703db2`
rollout got 28 deg worse) while descent cost -1.68 deg.

WHY THE PROJECTION DECLINES SO OFTEN, MEASURED
Instrumenting its four gates over 42 episodes: 45% have no unstable resting frame
under its own touching-and-slow rest rule, 26% reach the final gate and find NO tip
angle in the 2-60 deg range that is both supportable and lowers the centre of mass,
and 29% fire. That last number is the mechanism: the projection searches ONE
rotational degree of freedom about a heuristically chosen pivot axis, so when the
body needs to turn about a different axis there is nothing in its candidate list
that helps. Descent searches all three.

THE COMPOSITE ARMS ARE THE INTERESTING ONES
If the projection wins on plausibility and descent wins on error, the answer is
not to choose: descend first, then project only the frames still unstable.
Descent already reaches ~5%, so the projection fires rarely, and its bad
tie-breaks do least damage where they fire least.

THE NON-PENETRATION PRE-PASS, AND WHY IT IS REQUIRED FOR FAIRNESS
A first version of this probe reported the projection firing on 0% of episodes. The
cause is not a bug in the projection: the raw two-pass trunk's predicted points
PENETRATE the ground plane by up to 0.4 object radii, and the projection's final gate
asks for a tip angle that is both supportable and lowers the centre of mass, which no
angle satisfies when the body is buried. The deployed pipeline never feeds it such a
trajectory -- it applies the deterministic non-penetration safeguard first.

So every arm here runs on a trajectory that has been through that same safeguard
(`GaussianContactRigidCorrector._project`, the deployed one), which is the honest
comparison. It is worth recording that E27's descent needs no such preparation: it
re-seats the body on the plane at every step by construction, so penetration cannot
reach it. That robustness is a real property of the method, not an artefact.

A second composite follows directly from stage D. Plain descent stalls on balanced
poses, which are stationary points where the height gradient vanishes; the
momentum-and-noise variant escapes them but costs +3.5 deg when applied everywhere.
So apply it ONLY to the frames plain descent leaves unstable. The barrier is paid for
where it actually bites and nowhere else.

AND ONE EXTENSION
`--window contact` applies descent at every frame TOUCHING the plane rather than
only the last ten, which tests whether E27's gain extends to the bounce phase or
is specific to rest.

A NOTE ON THE MARGIN AND VERTICAL SEATING
`frame_margin` asks whether the centre of mass projects inside the contact
footprint, which is invariant to shifting the object and its centre of mass
together along the plane normal. So evaluating a descended rotation against the
model's unshifted centre of mass is exact, not an approximation -- E27 relied on
the same property.

No training. Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import (
    GaussianContactRigidCorrector, point_plane_distance,
)
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from experiments.angular_contact_expert_v1.stable_pose_projection import (
    CONTACT_BAND, project_to_stable_pose,
)
from experiments.angular_contact_expert_v1.support_polygon import frame_margin

from .e37_rest_onset import rest_onset
from .e15_mixture_head import build, to_device
from .e27_energy_refine import settle

DEG = 180.0 / math.pi
ARMS = ("model", "projection", "descent", "descent_then_projection",
        "descent_then_kick")


def touching_frames(position, radius, point_mask, boundary_point, normal,
                    boundary_mask) -> np.ndarray:
    """Frames where the body's nearest point is within the contact band. [T]"""
    distance = point_plane_distance(position, boundary_point, normal)
    valid = point_mask[:, None, :, None] & boundary_mask[:, None, None, :]
    nearest = distance.masked_fill(~valid, torch.inf).amin((2, 3)) / radius[:, None]
    return (nearest <= CONTACT_BAND)[0].cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=104)
    parser.add_argument("--rest-window", type=int, default=10)
    parser.add_argument("--skip-never-rest", action="store_true",
                        help="drop episodes still moving at the horizon even "
                        "under --window rest, so the two windows can be "
                        "compared on the SAME episode set")
    parser.add_argument("--onset-tolerance", type=float, default=1.0,
                        help="degrees from the final pose, for --window derived")
    parser.add_argument("--com-fraction", type=float, default=0.01,
                        help="COM tolerance as a fraction of radius")
    parser.add_argument("--window", choices=("rest", "contact", "derived"),
                        default="rest",
                        help="rest: last N frames, matching E27. derived: the "
                        "measured rest onset (E37 found the last-N assumption "
                        "wrong in 45% of episodes, swallowing a mean 7.4 moving "
                        "frames, and 21% of episodes never rest at all -- those "
                        "are SKIPPED here rather than force-settled). contact: every "
                             "frame touching the plane, to test the bounce phase.")
    parser.add_argument("--no-seat", action="store_true",
                        help="skip the non-penetration pre-pass, to reproduce the "
                             "projection's 0%% firing rate on a buried trajectory")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--rate", type=float, default=0.05)
    args = parser.parse_args()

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

    pool = dataset(args.dataset, manifest, "validation", families=("rigid",),
                   seed=args.seed)
    stride = max(len(pool) // args.episodes, 1)
    totals = {f"{a}_{m}": 0.0 for a in ARMS
              for m in ("unstable", "margin", "error")}
    applied = repaired = 0.0
    scored = 0
    never_rest = 0

    for index in range(0, len(pool), stride):
        batch = to_device(pool[index], device)
        with torch.no_grad():
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
        boundaries = (
            {key: batch[key] for key in BOUNDARY_KEYS}
            if all(key in batch for key in BOUNDARY_KEYS)
            else floor_as_boundary(batch["floor_z"])
        )
        normal_all = F.normalize(boundaries["boundary_normal"], dim=-1, eps=1e-8)
        valid = (targets.valid_rotation
                 & batch["target_mask"].any(2))[0].cpu().numpy()
        frames = output.rotation.shape[1]
        shape, _, radius = centered_reference(batch["x1"], batch["input_mask"])

        # The deployed non-penetration safeguard, applied to every frame before
        # either plausibility fix sees the trajectory. Without it the raw trunk
        # buries the body and the discrete projection cannot fire at all.
        predicted_com, predicted_position = output.com, output.position
        if not args.no_seat:
            with torch.no_grad():
                seated_com, seated_position, _ = (
                    GaussianContactRigidCorrector._project(
                        output.com[0], output.rotation[0],
                        shape[0][None].expand(frames, -1, -1),
                        batch["input_mask"][0][None].expand(frames, -1),
                        boundaries["boundary_point"][0][None].expand(frames, -1, -1),
                        normal_all[0][None].expand(frames, -1, -1),
                        boundaries["boundary_mask"][0][None].expand(frames, -1),
                    )
                )
            predicted_com = seated_com[None]
            predicted_position = seated_position[None]

        if args.skip_never_rest or args.window == "derived":
            onset_check = rest_onset(
                targets.rotation[0], targets.com[0], float(targets.radius[0]),
                torch.as_tensor(valid), args.onset_tolerance, args.com_fraction,
            )
            if onset_check >= frames - 1:
                never_rest += 1
                continue

        if args.window == "rest":
            window = np.zeros(frames, dtype=bool)
            window[max(frames - args.rest_window, 0):] = True
        elif args.window == "derived":
            # An object that is still moving at the horizon has no resting pose,
            # so "impossible resting pose" is undefined for it and forcing a
            # static-equilibrium pose onto it is simply wrong. Skip, and report
            # how many were skipped so the denominator stays honest.
            window = np.zeros(frames, dtype=bool)
            window[onset_check:] = True
        else:
            window = touching_frames(
                predicted_position, radius, batch["input_mask"],
                boundaries["boundary_point"], normal_all,
                boundaries["boundary_mask"],
            )
        chosen = np.nonzero(valid & window)[0]
        if not len(chosen):
            continue

        mask = batch["input_mask"][0]
        cloud = shape[0][mask].double()
        normal = normal_all[0, 0].double()
        mask_np = mask.cpu().numpy().astype(bool)
        cloud_np = shape[0].cpu().numpy()
        radius_value = float(radius[0])

        def margin_of(rotation, frame):
            com = predicted_com[0, frame].double()
            position = (com[None] + torch.as_tensor(cloud_np).double()
                        @ rotation).numpy()
            return frame_margin(position, com.numpy(), mask_np,
                                normal.numpy(), radius_value)[0]

        # ---- arm: the discrete projection, on the WHOLE trajectory -----------
        with torch.no_grad():
            projected = project_to_stable_pose(
                predicted_position, predicted_com, output.rotation, shape, radius,
                batch["input_mask"], boundaries["boundary_point"],
                boundaries["boundary_normal"], boundaries["boundary_mask"],
            )
        applied += float(projected.applied[0])

        # ---- arm: seated descent, frame by frame ----------------------------
        descended = {}
        for frame in chosen:
            descended[frame] = settle(
                cloud, output.rotation[0, frame].double(), None, normal, None,
                steps=args.steps, rate=args.rate, momentum=0.0, temperature=0.0,
            )

        # ---- arm: descent, then the projection only where still unstable -----
        # Build a trajectory carrying the descended poses, then hand it to the
        # projection, which fires only on frames it still judges unsupportable.
        composite_rotation = output.rotation.clone().double()
        for frame, refined in descended.items():
            composite_rotation[0, frame] = refined
        composite_position = (
            predicted_com[:, :, None].double()
            + torch.einsum("btni,btij->btnj",
                           shape[:, None].double().expand(-1, frames, -1, -1),
                           composite_rotation)
        )
        still = [f for f in chosen if margin_of(descended[f], f) > 0]
        repaired += float(bool(still))

        # Composite 2: re-descend the residual with momentum and annealed noise,
        # which stage D showed escapes balanced poses. Paid only where needed.
        kicked = dict(descended)
        for frame in still:
            kicked[frame] = settle(
                cloud, output.rotation[0, frame].double(), None, normal, None,
                steps=args.steps, rate=args.rate, momentum=0.9, temperature=0.05,
            )
        if still:
            with torch.no_grad():
                composite = project_to_stable_pose(
                    composite_position.float(), predicted_com,
                    composite_rotation.float(), shape, radius,
                    batch["input_mask"], boundaries["boundary_point"],
                    boundaries["boundary_normal"], boundaries["boundary_mask"],
                )
            composite_rotation = composite.rotation.double()

        sequences = {
            "model": {f: output.rotation[0, f].double() for f in chosen},
            "projection": {f: projected.rotation[0, f].double() for f in chosen},
            "descent": descended,
            "descent_then_projection": {
                f: composite_rotation[0, f] for f in chosen
            },
            "descent_then_kick": kicked,
        }
        for arm, poses in sequences.items():
            margins, errors = [], []
            for frame in chosen:
                rotation = poses[frame]
                margins.append(margin_of(rotation, frame))
                errors.append(float(rotation_geodesic(
                    rotation.float()[None], targets.rotation[0, frame][None],
                ) * DEG))
            totals[f"{arm}_unstable"] += float((np.array(margins) > 0).mean())
            totals[f"{arm}_margin"] += float(np.mean(margins))
            totals[f"{arm}_error"] += float(np.mean(errors))
        scored += 1
        if scored % 16 == 0:
            print(f"    scored {scored}", flush=True)

    if not scored:
        raise SystemExit("no episodes scored")
    mean = {k: v / scored for k, v in totals.items()}
    print(f"\n  {scored} validation episodes, window={args.window}")
    if never_rest:
        print(f"  {never_rest} episodes SKIPPED: still moving at the horizon, so "
              f"they have no resting pose to be impossible")
    print()
    print(f"  {'arm':<34} {'unstable':>9} {'margin':>9} {'rotation error':>15}")
    print(f"  {'-'*34} {'-'*9} {'-'*9} {'-'*15}")
    labels = {
        "model": "regression model (baseline)",
        "projection": "discrete stable-pose projection",
        "descent": "seated energy descent",
        "descent_then_projection": "descent, then projection on residual",
        "descent_then_kick": "descent, then noise-kick on residual",
    }
    for arm in ARMS:
        print(f"  {labels[arm]:<34} {mean[f'{arm}_unstable']:>8.0%} "
              f"{mean[f'{arm}_margin']:>9.3f} {mean[f'{arm}_error']:>14.2f}°")
    print(f"\n  projection fired on {applied / scored:.0%} of episodes; "
          f"descent left residual instability in {repaired / scored:.0%}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e29_plausibility_shootout", "episodes": scored,
        "never_rest_skipped": never_rest, "window": args.window,
        "non_penetration_prepass": not args.no_seat, "window": args.window, "steps": args.steps, "rate": args.rate,
        "projection_applied_fraction": applied / scored,
        "descent_residual_fraction": repaired / scored,
        "means": mean, "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    order = sorted(("projection", "descent", "descent_then_projection",
                    "descent_then_kick"),
                   key=lambda a: mean[f"{a}_unstable"])
    best = order[0]
    print(f"    fewest impossible poses: '{best}' at {mean[f'{best}_unstable']:.0%} "
          f"(baseline {mean['model_unstable']:.0%})")
    for arm in ("projection", "descent", "descent_then_projection",
                "descent_then_kick"):
        cost = mean[f"{arm}_error"] - mean["model_error"]
        print(f"      {labels[arm]:<38} {mean[f'{arm}_unstable']:>5.0%} "
              f"at {cost:+.2f}° error")
    if mean["descent_unstable"] < mean["projection_unstable"] - 0.03 \
            and mean["descent_error"] <= mean["projection_error"]:
        print("\n    DESCENT WINS OUTRIGHT on a shared metric -- fewer impossible poses")
        print("    AND lower pose error than the discrete projection. Replace it.")
    elif mean["projection_unstable"] < mean["descent_unstable"] - 0.03:
        print("\n    THE PROJECTION STILL WINS on plausibility. Keep it, and treat E27")
        print("    as a confirmation of the mechanism rather than a replacement.")
    else:
        print("\n    The two are within noise of each other on plausibility; decide on")
        print("    pose error and on which is simpler to defend.")


if __name__ == "__main__":
    main()
