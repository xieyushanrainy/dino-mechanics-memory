#!/usr/bin/env python3
"""E26 (stage C): anchor the trajectory on its ENDPOINT instead of rolling forward.

THE IDEA
The model currently predicts 59 frames forward and hopes the last one is plausible.
Error accumulates toward exactly the frames we care about -- the resting pose. Invert
it: predict the resting pose first, then interpolate from the observed pose to it.

THE ORACLE COMES FIRST, AND IT IS WHAT MAKES THIS DECISIVE
Testing with a PREDICTED endpoint confounds two questions: whether endpoint-first
is a good structure, and whether we can predict the endpoint. So the primary arm
hands the interpolation the TRUE resting pose. That measures the ceiling of the
whole approach:

  oracle interpolation much better than the model -> the structure is right, and
      the remaining work is endpoint prediction (stage B).
  oracle interpolation no better               -> the structure is wrong and no
      amount of endpoint accuracy rescues it. Stop here.

Same move as E6, which spent nothing and closed an entire direction.

WHAT IS INTERPOLATED
Rotation by SLERP from the observed pose at x1 to the terminal pose, on a timing
profile taken from the model's own predicted rest onset -- which is available at
inference, so the arm is realisable apart from the endpoint itself. Translation is
left as the model predicted it, so this isolates rotation.

Three arms:
  model         the regression model's trajectory, unchanged (baseline)
  oracle        SLERP to the TRUE resting pose (the ceiling)
  model-end     SLERP to the MODEL's OWN predicted resting pose -- tests the
                structure alone, with no better endpoint information than the
                model already has

That third arm is the one that isolates the structural claim: same information,
different arrangement.

No training. Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from experiments.angular_contact_expert_v1.support_polygon import frame_margin

from .e15_mixture_head import build, to_device

DEG = 180.0 / math.pi


def slerp(start: np.ndarray, end: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """Geodesic interpolation between two rotations. Returns [T,3,3].

    Implemented as start @ exp(t * log(start^T end)), which stays on SO(3) by
    construction rather than needing re-orthonormalisation.
    """
    relative = start.T @ end
    trace = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    theta = math.acos(trace)
    if theta < 1e-8:
        return np.repeat(start[None], len(fractions), axis=0)
    # The bracketed formula is the COLUMN-vector convention; `relative` is in
    # this project's ROW-vector convention, which is its transpose, so the
    # extracted axis comes out negated. Validation caught this: the path had the
    # right angle (0 -> 110 deg) but missed the endpoint by 1.7.
    axis = -np.array([relative[2, 1] - relative[1, 2],
                      relative[0, 2] - relative[2, 0],
                      relative[1, 0] - relative[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-8:
        values, vectors = np.linalg.eigh((relative + relative.T) / 2.0)
        axis = vectors[:, int(np.argmax(values))]
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    outer = np.outer(axis, axis)
    out = np.empty((len(fractions), 3, 3))
    for index, fraction in enumerate(fractions):
        angle = theta * float(fraction)
        column = (math.cos(angle) * np.eye(3) + math.sin(angle) * cross
                  + (1 - math.cos(angle)) * outer)
        out[index] = start @ column.T
    return out


def rest_profile(com: np.ndarray, radius: float, frames: int,
                 speed: float = 0.01) -> np.ndarray:
    """Interpolation fractions: rise to 1 by the predicted rest onset, then hold.

    Rest onset is read from the model's OWN predicted centre-of-mass speed, so
    nothing here needs the ground truth.
    """
    step = np.linalg.norm(np.diff(com, axis=0), axis=-1) / max(radius, 1e-9)
    slow = np.concatenate(([False], step <= speed))
    onset = int(np.argmax(slow)) if slow.any() else frames - 1
    onset = max(onset, 2)
    fractions = np.clip(np.arange(frames) / onset, 0.0, 1.0)
    return fractions


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rest-window", type=int, default=10)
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
    arms = ("model", "oracle", "model_end")
    totals = {f"{a}_{m}": 0.0 for a in arms
              for m in ("all", "rest", "unstable")}
    scored = 0
    with torch.no_grad():
        for index in range(len(pool)):
            batch = to_device(pool[index], device)
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            valid = (targets.valid_rotation
                     & batch["target_mask"].any(2))[0].cpu().numpy()
            if not valid.any():
                continue
            shape, _, radius = centered_reference(batch["x1"], batch["input_mask"])
            frames = output.rotation.shape[1]
            com = output.com[0].cpu().numpy()
            fractions = rest_profile(com, float(radius[0]), frames)
            start = batch["x1"]
            # The observed pose is the identity in this project's gauge: targets
            # are expressed relative to x1, so interpolation starts at I.
            observed = np.eye(3)
            truth = targets.rotation[0].cpu().numpy()
            predicted = output.rotation[0].cpu().numpy()

            trajectories = {
                "model": predicted,
                "oracle": slerp(observed, truth[-1], fractions),
                "model_end": slerp(observed, predicted[-1], fractions),
            }
            window = np.zeros(frames, dtype=bool)
            window[max(frames - args.rest_window, 0):] = True

            mask_np = batch["input_mask"][0].cpu().numpy().astype(bool)
            cloud = shape[0].cpu().numpy()
            normal = torch.nn.functional.normalize(
                batch["boundary_normal"], dim=-1, eps=1e-8,
            )[0, 0].cpu().numpy()
            radius_value = float(radius[0])
            for name, rotations in trajectories.items():
                error = np.array([
                    float(rotation_geodesic(
                        torch.tensor(rotations[f], dtype=torch.float32)[None],
                        targets.rotation[0, f][None].cpu(),
                    ) * DEG) for f in range(frames)
                ])
                totals[f"{name}_all"] += float(error[valid].mean())
                rest = valid & window
                if rest.any():
                    totals[f"{name}_rest"] += float(error[rest].mean())
                # Plausibility of the resting pose this arm produces.
                margins = []
                for f in np.nonzero(rest)[0]:
                    position = com[f] + cloud @ rotations[f]
                    value, _ = frame_margin(
                        position, com[f], mask_np, normal, radius_value,
                    )
                    margins.append(value)
                if margins:
                    totals[f"{name}_unstable"] += float(
                        (np.array(margins) > 0).mean()
                    )
            scored += 1
            if scored % 48 == 0:
                print(f"    scored {scored}", flush=True)

    mean = {k: v / max(scored, 1) for k, v in totals.items()}
    print(f"\n  {scored} validation episodes\n")
    print(f"  {'arm':<38} {'all frames':>11} {'resting':>9} {'unstable':>9}")
    print(f"  {'-'*38} {'-'*11} {'-'*9} {'-'*9}")
    labels = {
        "model": "regression model (baseline)",
        "oracle": "SLERP to the TRUE endpoint (ceiling)",
        "model_end": "SLERP to the model's own endpoint",
    }
    for arm in arms:
        print(f"  {labels[arm]:<38} {mean[f'{arm}_all']:>10.2f}° "
              f"{mean[f'{arm}_rest']:>8.2f}° {mean[f'{arm}_unstable']:>8.0%}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e26_endpoint_first", "episodes": scored,
        "means": mean, "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    ceiling = mean["model_all"] - mean["oracle_all"]
    structure = mean["model_all"] - mean["model_end_all"]
    print(f"    oracle endpoint is worth {ceiling:+.2f}° over the whole trajectory")
    print(f"    same-information restructure is worth {structure:+.2f}°")
    if ceiling < 3.0:
        print("\n    ENDPOINT-FIRST IS NOT THE STRUCTURE. Even a PERFECT resting pose,")
        print("    interpolated, does not beat rolling forward -- so improving endpoint")
        print("    prediction cannot rescue it. The trajectory's error is not")
        print("    concentrated at its end in a way interpolation can exploit. Stop.")
    elif structure > 1.0:
        print("\n    THE RESTRUCTURE ALONE HELPS, with no new information: interpolating")
        print("    to the model's own endpoint beats its own trajectory. That is a free")
        print("    gain, and the oracle says endpoint prediction is worth pursuing on")
        print("    top of it.")
    else:
        print("\n    The oracle shows real headroom, but the restructure alone does not")
        print("    capture it -- the gain depends entirely on predicting the endpoint")
        print("    better, which is stage B's job. Read the two together.")


if __name__ == "__main__":
    main()
