#!/usr/bin/env python3
"""E31: WEIGHT the mixture heads by physics instead of picking one.

WHY THIS FOLLOWS FROM E28
E28 scored each of the K heads by how far it has to rotate to reach a resting energy
minimum, and picked the smallest. The result was split:

    K=5   select 55.83 vs random 62.71 (+6.88 over chance) vs committed 54.90
    K=8   select 66.55 vs random 72.17 (+5.63 over chance) vs committed 56.05

The physics score beats chance in both -- the first thing in this project to do so at
selection, against E16's learned selector at 0.96x chance -- and loses to the plain
chordal mean in both. The explanation is not that the score is worthless: hard
selection DISCARDS K-1 predictions, and averaging K noisy poses is itself a decent
estimator. E22 saw the same shape, where the mixture density model weighted rather
than selected.

So the question this probe asks is the obvious one E28 leaves open: does a
physics-WEIGHTED average beat a uniform one? Weights

    w_k  proportional to  exp(-d_k / temperature)

with d_k the descent distance of head k in degrees. The temperature sweep has the
control built into it: as temperature grows the weights become uniform and the arm
becomes exactly the committed chordal mean, so any gain is visible as a curve rather
than a single comparison, and a flat curve is a clean negative.

This is the soft counterpart of E28, not a repeat: E28 tested argmin, this tests the
whole family between argmin (temperature -> 0) and the mean (temperature -> infinity).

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
from .mixture_head import project_to_so3
from .e27_energy_refine import settle

DEG = 180.0 / math.pi
TEMPERATURES = (2.0, 5.0, 10.0, 25.0, 60.0, 180.0)


def weighted_chordal(stack: torch.Tensor, weights: np.ndarray) -> torch.Tensor:
    """Weighted chordal mean of rotations: average, then project back to SO(3).

    The chordal (Frobenius) mean has this closed form, unlike the geodesic mean.
    With uniform weights it reduces exactly to the committed pose, which is what
    makes the temperature sweep self-controlling.
    """
    tensor = torch.as_tensor(weights, dtype=stack.dtype, device=stack.device)
    blended = (stack * tensor[:, None, None]).sum(0) / tensor.sum()
    return project_to_so3(blended[None].float())[0].to(stack.dtype)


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
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--rate", type=float, default=0.05)
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    heads = int(state.get("heads", 1))
    if heads < 2:
        raise SystemExit(f"--checkpoint has {heads} head(s); E31 needs a K>1 mixture")
    seed_all(args.seed)
    model = build(config, device, heads, config.model.blocks, "kabsch")
    model.load_state_dict(state["model"], strict=True)
    model.gradient_checkpointing = False
    model.eval()

    pool = dataset(args.dataset, manifest, "validation", families=("rigid",),
                   seed=args.seed)
    stride = max(len(pool) // args.episodes, 1)
    arms = ["uniform"] + [f"t{t:g}" for t in TEMPERATURES] + ["argmin"]
    totals = {f"{a}_{m}": 0.0 for a in arms
              for m in ("error", "unstable", "settled_error", "settled_unstable")}
    scored = 0

    for index in range(0, len(pool), stride):
        batch = to_device(pool[index], device)
        with torch.no_grad():
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
        stack = model.final_kabsch.stack
        valid = (targets.valid_rotation
                 & batch["target_mask"].any(2))[0].cpu().numpy()
        frames = output.rotation.shape[1]
        window = np.zeros(frames, dtype=bool)
        window[max(frames - args.rest_window, 0):] = True
        rest = np.nonzero(valid & window)[0]
        if not len(rest):
            continue

        shape, _, radius = centered_reference(batch["x1"], batch["input_mask"])
        mask = batch["input_mask"][0]
        cloud = shape[0][mask].double()
        normal = torch.nn.functional.normalize(
            batch["boundary_normal"], dim=-1, eps=1e-8,
        )[0, 0].double()
        mask_np = mask.cpu().numpy().astype(bool)
        cloud_np = torch.as_tensor(shape[0].cpu().numpy()).double()
        radius_value = float(radius[0])

        def margin_of(rotation, frame):
            com = output.com[0, frame].double()
            position = (com[None] + cloud_np @ rotation).numpy()
            return frame_margin(position, com.numpy(), mask_np, normal.numpy(),
                                radius_value)[0]

        # One descent per head on the terminal resting pose gives the score.
        last = int(rest[-1])
        distances = np.array([
            float(rotation_geodesic(
                stack[0, k, last].float()[None],
                settle(cloud, stack[0, k, last].double(), None, normal, None,
                       steps=args.steps, rate=args.rate).float()[None],
            ) * DEG) for k in range(heads)
        ])

        schemes = {"uniform": np.ones(heads)}
        for temperature in TEMPERATURES:
            shifted = -(distances - distances.min()) / temperature
            schemes[f"t{temperature:g}"] = np.exp(shifted)
        hard = np.zeros(heads); hard[int(np.argmin(distances))] = 1.0
        schemes["argmin"] = hard

        for arm, weights in schemes.items():
            errors, margins = [], []
            settled_errors, settled_margins = [], []
            for frame in rest:
                blended = weighted_chordal(stack[0, :, frame].double(), weights)
                errors.append(float(rotation_geodesic(
                    blended.float()[None], targets.rotation[0, frame][None],
                ) * DEG))
                margins.append(margin_of(blended, frame))
                refined = settle(cloud, blended, None, normal, None,
                                 steps=args.steps, rate=args.rate)
                settled_errors.append(float(rotation_geodesic(
                    refined.float()[None], targets.rotation[0, frame][None],
                ) * DEG))
                settled_margins.append(margin_of(refined, frame))
            totals[f"{arm}_error"] += float(np.mean(errors))
            totals[f"{arm}_unstable"] += float((np.array(margins) > 0).mean())
            totals[f"{arm}_settled_error"] += float(np.mean(settled_errors))
            totals[f"{arm}_settled_unstable"] += float(
                (np.array(settled_margins) > 0).mean()
            )
        scored += 1
        if scored % 8 == 0:
            print(f"    scored {scored}", flush=True)

    if not scored:
        raise SystemExit("no episodes scored")
    mean = {k: v / scored for k, v in totals.items()}
    print(f"\n  K={heads}, {scored} validation episodes, resting window")
    print("  weights proportional to exp(-descent_distance / temperature)\n")
    print(f"  {'weighting':<26} {'error':>8} {'unstable':>9} "
          f"{'+settled':>9} {'unstable':>9}")
    print(f"  {'-'*26} {'-'*8} {'-'*9} {'-'*9} {'-'*9}")
    labels = {"uniform": "uniform (= committed)", "argmin": "argmin (= E28 select)"}
    for arm in arms:
        label = labels.get(arm, f"temperature {arm[1:]}°")
        print(f"  {label:<26} {mean[f'{arm}_error']:>7.2f}° "
              f"{mean[f'{arm}_unstable']:>8.0%} "
              f"{mean[f'{arm}_settled_error']:>8.2f}° "
              f"{mean[f'{arm}_settled_unstable']:>8.0%}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e31_physics_weighted", "heads": heads, "episodes": scored,
        "temperatures": list(TEMPERATURES), "means": mean,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    best = min([f"t{t:g}" for t in TEMPERATURES],
               key=lambda a: mean[f"{a}_error"])
    gain = mean["uniform_error"] - mean[f"{best}_error"]
    settled_gain = (mean["uniform_settled_error"]
                    - mean[f"{best}_settled_error"])
    print(f"    best temperature {best[1:]}°: {mean[f'{best}_error']:.2f}° "
          f"vs uniform {mean['uniform_error']:.2f}° ({gain:+.2f}°)")
    print(f"    after settling: {mean[f'{best}_settled_error']:.2f}° vs "
          f"{mean['uniform_settled_error']:.2f}° ({settled_gain:+.2f}°)")
    # The SETTLED column is the one that decides, because seated descent (E27) is
    # free and is being deployed regardless. A pre-settling gain that vanishes after
    # settling is the two mechanisms double-counting the same physics signal, not a
    # second improvement -- which is exactly what K=5 showed (+1.28 before, -1.82
    # after), so gating the verdict on the raw gain alone would have been wrong.
    if settled_gain > 0.5:
        print("\n    PHYSICS WEIGHTING BEATS UNIFORM AVERAGING, and the gain survives")
        print("    seated descent, so the two are not redundant. Deploy both.")
    elif gain > 0.5:
        print(f"\n    REDUNDANT WITH DESCENT. Weighting gains {gain:+.2f}° on its own but")
        print(f"    {settled_gain:+.2f}° once descent is also applied: both read the same")
        print("    physics, and descent is the better way to spend it. Deploy descent")
        print("    on the plain committed mean and drop the weighting.")
    else:
        print("\n    NO GAIN AT ANY TEMPERATURE. Uniform averaging is the best use of")
        print("    the mixture, so the physics score -- though above chance at picking")
        print("    -- adds nothing to the committed pose. Selection AND weighting are")
        print("    now both closed, by physics as they were by learning.")


if __name__ == "__main__":
    main()
