#!/usr/bin/env python3
"""E27 (stage D): settle the resting pose by minimising a physical energy.

THE IDEA
The existing stable-pose projection tips the object about its contact edge and
picks the smallest tip that becomes supportable -- a discrete geometric search over
a fixed angle list. It works (unstable rest 0.4661 -> 0.2865) but it is a search,
not a physical relaxation, and its tie-breaks have picked visibly wrong directions
(the `01703db2...` rollout got worse by 28 deg).

The alternative is continuous: treat the predicted pose as an initial guess and
roll the object downhill on its potential energy at inference, which is what a real
object does. Same family as "Geometrically Plausible Object Pose Refinement using
Differentiable Simulation" (arXiv 2603.20992).

THE ENERGY, AND WHY SEATING IS A CONSTRAINT
The object is re-seated on the plane at every step, so the energy is the
centre-of-mass height of a RESTING object as a function of orientation alone -- a
landscape whose minima are exactly the statically stable faces. Validated on an
edge-balanced cube: from 44, 35 and 20 deg of tilt the descent rotates back by
43.9, 35.0 and 19.9 deg respectively, landing flat and turning a positive support
margin into -0.57.

An earlier version optimised rotation together with a free vertical offset under a
penetration penalty, and failed: sinking the object lowers the centre of mass more
cheaply than rotating does, so it moved 50-67 deg and sometimes ended LESS stable.

WHY THIS IS NOT THE FAILED STABILITY LOSS
Six configurations failed to LEARN stability as a training term, hitting an
optimisation barrier. This descends on the POSE at inference instead of on network
weights, so the search is three-dimensional rather than million-dimensional and the
landscape is an explicit physical quantity. The barrier is still there -- a balanced
pose is a stationary point where the height gradient vanishes -- which is why one
arm adds decaying noise to escape it.

ARMS
  model                     the regression model's resting pose, unchanged
  seated descent            pure descent on seated centre-of-mass height  [NEW]
  seated + momentum & noise the same, with momentum and annealed kicks  [NEW]

Reported on the metric that matters for the goal -- fraction of resting frames
whose support margin is positive, i.e. physically impossible -- alongside the
rotation error, so a plausibility gain bought with a large pose change is visible.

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
from dino_mechanics_memory.contact_corrector import axis_angle_rotation
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from experiments.angular_contact_expert_v1.support_polygon import frame_margin

from .e15_mixture_head import build, to_device

DEG = 180.0 / math.pi


def settle(cloud: torch.Tensor, rotation: torch.Tensor, com: torch.Tensor,
           normal: torch.Tensor, plane_point: torch.Tensor,
           steps: int = 120, rate: float = 0.05, momentum: float = 0.0,
           temperature: float = 0.0) -> torch.Tensor:
    """Roll a seated rigid pose downhill on centre-of-mass height.

    THE ENERGY IS A FUNCTION OF ORIENTATION ALONE
    A first version optimised the rotation and a free vertical offset together,
    with a penetration penalty. Validation on an edge-balanced cube showed why that
    fails: the cheapest way to lower the centre of mass is to sink the object into
    the plane and pay the penalty, not to rotate, so the descent moved 50-67 deg and
    sometimes ended LESS stable than it started.

    Seating is a constraint, not something to optimise. At every step the object is
    placed so its lowest point exactly touches the plane, which makes the energy the
    height of a resting object as a function of orientation -- a landscape whose
    minima ARE the statically stable faces.

    `temperature` adds decaying random kicks, because a balanced pose is a
    stationary point of that landscape: the height gradient vanishes there, so pure
    descent cannot leave it. This is the same barrier that defeated six attempts to
    learn stability as a loss term, and noise is the standard way past it.
    """
    delta = torch.zeros(3, requires_grad=True, dtype=cloud.dtype)
    velocity = torch.zeros(3, dtype=cloud.dtype)
    best_delta, best_energy = delta.detach().clone(), float("inf")
    for step in range(steps):
        turned = rotation @ axis_angle_rotation(delta[None])[0]
        along = (cloud @ turned) @ normal
        # Seat the object: shift so the lowest point lies on the plane. The centre
        # of mass then sits at -min(along) above it.
        height = -along.min()
        gradient, = torch.autograd.grad(height, (delta,))
        with torch.no_grad():
            if float(height) < best_energy:
                best_energy = float(height)
                best_delta = delta.detach().clone()
            velocity = momentum * velocity - rate * gradient
            delta += velocity
            if temperature > 0.0:
                decay = temperature * (1.0 - step / max(steps - 1, 1))
                delta += decay * torch.randn_like(delta)
    with torch.no_grad():
        return rotation @ axis_angle_rotation(best_delta[None])[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--device", default="cpu",
                        help="cpu: the inner loop is tiny and autograd-heavy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=104)
    parser.add_argument("--rest-window", type=int, default=10)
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
    arms = ("model", "energy", "energy_momentum")
    totals = {f"{a}_{m}": 0.0 for a in arms for m in ("unstable", "margin", "error")}
    scored = 0
    for index in range(0, len(pool), stride):
        batch = to_device(pool[index], device)
        with torch.no_grad():
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
        valid = (targets.valid_rotation
                 & batch["target_mask"].any(2))[0].cpu().numpy()
        if not valid.any():
            continue
        shape, _, radius = centered_reference(batch["x1"], batch["input_mask"])
        mask = batch["input_mask"][0]
        cloud = shape[0][mask].double()
        normal = torch.nn.functional.normalize(
            batch["boundary_normal"], dim=-1, eps=1e-8,
        )[0, 0].double()
        plane_point = batch["boundary_point"][0, 0].double()
        frames = output.rotation.shape[1]
        window = np.zeros(frames, dtype=bool)
        window[max(frames - args.rest_window, 0):] = True
        rest = np.nonzero(valid & window)[0]
        if not len(rest):
            continue
        mask_np = mask.cpu().numpy().astype(bool)
        radius_value = float(radius[0])
        cloud_np = shape[0].cpu().numpy()

        for arm, settings in (("model", None), ("energy", (0.0, 0.0)),
                              ("energy_momentum", (0.9, 0.05))):
            margins, errors = [], []
            for frame in rest:
                rotation = output.rotation[0, frame].double()
                com = output.com[0, frame].double()
                if settings is None:
                    refined = rotation
                else:
                    momentum, temperature = settings
                    refined = settle(
                        cloud, rotation, com, normal, plane_point,
                        steps=args.steps, rate=args.rate, momentum=momentum,
                        temperature=temperature,
                    )
                position = (com[None] + torch.as_tensor(cloud_np).double()
                            @ refined).numpy()
                value, _ = frame_margin(
                    position, com.numpy(), mask_np, normal.numpy(), radius_value,
                )
                margins.append(value)
                errors.append(float(
                    rotation_geodesic(refined.float()[None],
                                      targets.rotation[0, frame][None]) * DEG
                ))
            totals[f"{arm}_unstable"] += float((np.array(margins) > 0).mean())
            totals[f"{arm}_margin"] += float(np.mean(margins))
            totals[f"{arm}_error"] += float(np.mean(errors))
        scored += 1
        if scored % 16 == 0:
            print(f"    scored {scored}", flush=True)

    mean = {k: v / max(scored, 1) for k, v in totals.items()}
    print(f"\n  {scored} validation episodes, resting window\n")
    print(f"  {'arm':<28} {'unstable':>9} {'margin':>9} {'rotation error':>15}")
    print(f"  {'-'*28} {'-'*9} {'-'*9} {'-'*15}")
    labels = {"model": "regression model (baseline)",
              "energy": "seated descent  [NEW]",
              "energy_momentum": "seated + momentum & noise  [NEW]"}
    for arm in arms:
        print(f"  {labels[arm]:<28} {mean[f'{arm}_unstable']:>8.0%} "
              f"{mean[f'{arm}_margin']:>9.3f} {mean[f'{arm}_error']:>14.2f}°")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e27_energy_refine", "episodes": scored,
        "steps": args.steps, "rate": args.rate,
        "means": mean, "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    best = min(("energy", "energy_momentum"),
               key=lambda a: mean[f"{a}_unstable"])
    gain = mean["model_unstable"] - mean[f"{best}_unstable"]
    cost = mean[f"{best}_error"] - mean["model_error"]
    print(f"    best arm '{best}': unstable {mean['model_unstable']:.0%} -> "
          f"{mean[f'{best}_unstable']:.0%} ({-gain:+.0%})")
    print(f"    rotation error cost: {cost:+.2f}°")
    if gain > 0.10 and cost < 5.0:
        print("\n    ENERGY REFINEMENT WORKS. Physically impossible resting poses fall")
        print("    substantially at little cost in pose error, and unlike the six")
        print("    failed attempts to LEARN stability this descends on the pose at")
        print("    inference, where the optimisation barrier is small.")
    elif gain > 0.10:
        print(f"\n    Plausibility improves but pose error rises {cost:.1f}°. The descent")
        print("    is moving the object further from the truth to make it stable --")
        print("    check whether the energy needs a term anchoring it to the prediction.")
    else:
        print(f"\n    NO REAL GAIN ({-gain:+.0%}). Energy descent does not escape the")
        print("    unstable poses -- consistent with the barrier argument, and the")
        print("    discrete tip-to-stable projection remains the only thing that works.")


if __name__ == "__main__":
    main()
