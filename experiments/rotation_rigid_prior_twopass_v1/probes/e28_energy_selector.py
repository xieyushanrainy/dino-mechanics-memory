#!/usr/bin/env python3
"""E28: let PHYSICS pick which of the K mixture heads to commit to.

THE GAP THIS TARGETS
E15 established that the K-way mixture contains a good answer: at K=8 best-of-K
reaches 30.34 deg while the committed pose sits at 47.49. The information is in the
set; the failure is SELECTION. E16 measured a learned selector at 0.96x chance and
E17 found no collapse rule beating the single head, so selection-by-learning is
closed.

THE NEW MOVE
E27 (stage D) showed that seating a predicted pose and rolling it downhill on
centre-of-mass height improves both plausibility (unstable rest 69% -> 5%) and
rotation error (-1.68 deg), with no training. That descent also EMITS a score.
For each head we get three quantities for free:

  descent distance  how far the pose had to rotate to reach a resting minimum.
                    Small means the head already predicted a nearly-settled pose,
                    i.e. it is self-consistent with physics.
  seated height     the centre-of-mass height of the minimum it fell into.
  support margin    whether the settled pose is actually supportable.

Selecting on these does not ask which mode NATURE chose -- that is the ambiguity
that defeated E16. It asks which candidates are ADMISSIBLE. Stage D says 69% of the
model's resting poses are physically impossible, so there is a lot of admissibility
variation sitting unused.

WHY IT MIGHT NOT WORK, STATED IN ADVANCE
Energy can only separate candidates that are physically distinguishable. A cube on
face A and the same cube on face B are both minima and both admissible, so the score
is blind between them. The ceiling is therefore strictly below best-of-K, and where
it lands is the measurement. Absolute seated height additionally encodes a
dataset-level prior (prefer the flattest pose) rather than a per-episode prediction,
which is the argument for scoring on descent distance instead.

THE PRE-CHECK COMES FIRST AND CAN KILL THE IDEA FOR FREE
Before any selector is scored, the probe reports how much admissibility DIVERSITY
the heads actually carry: the fraction of episodes where at least one head settles
stable, and the spread of per-head margins. If every head is equally implausible in
most episodes there is nothing to select on, and that is the answer.

ARMS
  committed        the mixture's chordal mean -- what the model ships today
  oracle           per-episode best head by true error -- the ceiling
  random           a fixed-seed random head -- the CHANCE CONTROL, non-negotiable
                   after E16, because with K=5 a selector can look like it works
  select:descent   argmin mean descent distance                            [NEW]
  select:height    argmin mean seated height                               [NEW]
  select:margin    argmin mean support margin (deepest stable)             [NEW]

Every arm is reported twice: as the raw chosen pose, and after applying E27's
descent to it (select-then-settle), since stage D showed settling is free.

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
from .e27_energy_refine import settle

DEG = 180.0 / math.pi

SELECTORS = ("descent", "height", "margin")
ARMS = ("committed", "oracle", "random") + tuple(f"select_{s}" for s in SELECTORS)


def geodesic(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(rotation_geodesic(a.float()[None], b.float()[None]) * DEG)


def settle_and_score(cloud, rotation, normal, steps, rate):
    """Settle one pose and return (refined, descent distance, seated height)."""
    refined = settle(cloud, rotation, None, normal, None,
                     steps=steps, rate=rate, momentum=0.0, temperature=0.0)
    along = (cloud @ refined) @ normal
    return refined, geodesic(rotation, refined), float(-along.min())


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
        raise SystemExit(
            f"--checkpoint has {heads} head(s); E28 selects AMONG heads and is "
            "meaningless on a single-head model. Point it at a K>1 mixture."
        )
    seed_all(args.seed)
    model = build(config, device, heads, config.model.blocks, "kabsch")
    model.load_state_dict(state["model"], strict=True)
    model.gradient_checkpointing = False
    model.eval()

    pool = dataset(args.dataset, manifest, "validation", families=("rigid",),
                   seed=args.seed)
    stride = max(len(pool) // args.episodes, 1)
    rng = np.random.default_rng(args.seed)

    totals = {f"{a}_{m}": 0.0 for a in ARMS
              for m in ("error", "unstable", "settled_error", "settled_unstable")}
    # Pre-check accumulators: is there any admissibility diversity to exploit?
    any_stable_raw = any_stable_settled = 0.0
    margin_spread = 0.0
    agree = {s: 0.0 for s in SELECTORS}
    scored = 0

    for index in range(0, len(pool), stride):
        batch = to_device(pool[index], device)
        with torch.no_grad():
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
        stack = model.final_kabsch.stack            # [1,K,T,3,3]
        if stack is None:
            raise SystemExit("the mixture head did not expose its per-head stack")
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
        cloud_np = shape[0].cpu().numpy()
        radius_value = float(radius[0])

        def margin_of(rotation, frame):
            com = output.com[0, frame].double()
            position = (com[None] + torch.as_tensor(cloud_np).double()
                        @ rotation).numpy()
            return frame_margin(position, com.numpy(), mask_np, normal.numpy(),
                                radius_value)[0]

        # ---- score every head on the TERMINAL resting pose --------------------
        # One settle per head, not one per frame: the resting pose is by
        # definition nearly static across the window, so the last valid frame
        # carries the information and this keeps the probe cheap.
        last = int(rest[-1])
        scores = {"descent": [], "height": [], "margin": []}
        raw_margins, settled_margins = [], []
        for k in range(heads):
            rotation = stack[0, k, last].double()
            refined, distance, height = settle_and_score(
                cloud, rotation, normal, args.steps, args.rate,
            )
            scores["descent"].append(distance)
            scores["height"].append(height / max(radius_value, 1e-9))
            settled = margin_of(refined, last)
            scores["margin"].append(settled)
            raw_margins.append(margin_of(rotation, last))
            settled_margins.append(settled)

        any_stable_raw += float(min(raw_margins) < 0.0)
        any_stable_settled += float(min(settled_margins) < 0.0)
        margin_spread += float(np.std(raw_margins))

        # ---- resolve each arm to one head index ------------------------------
        truth_last = targets.rotation[0, last]
        head_error = [geodesic(stack[0, k, last], truth_last) for k in range(heads)]
        choice = {
            "oracle": int(np.argmin(head_error)),
            "random": int(rng.integers(heads)),
        }
        for selector in SELECTORS:
            choice[f"select_{selector}"] = int(np.argmin(scores[selector]))
            agree[selector] += float(
                choice[f"select_{selector}"] == choice["oracle"]
            )

        # ---- evaluate every arm over the resting window ----------------------
        for arm in ARMS:
            if arm == "committed":
                sequence = [output.rotation[0, f].double() for f in rest]
            else:
                k = choice[arm]
                sequence = [stack[0, k, f].double() for f in rest]
            errors, margins = [], []
            settled_errors, settled_margins_arm = [], []
            for rotation, frame in zip(sequence, rest):
                errors.append(geodesic(rotation, targets.rotation[0, frame]))
                margins.append(margin_of(rotation, frame))
                refined = settle(cloud, rotation, None, normal, None,
                                 steps=args.steps, rate=args.rate,
                                 momentum=0.0, temperature=0.0)
                settled_errors.append(
                    geodesic(refined, targets.rotation[0, frame])
                )
                settled_margins_arm.append(margin_of(refined, frame))
            totals[f"{arm}_error"] += float(np.mean(errors))
            totals[f"{arm}_unstable"] += float((np.array(margins) > 0).mean())
            totals[f"{arm}_settled_error"] += float(np.mean(settled_errors))
            totals[f"{arm}_settled_unstable"] += float(
                (np.array(settled_margins_arm) > 0).mean()
            )
        scored += 1
        if scored % 8 == 0:
            print(f"    scored {scored}", flush=True)

    if not scored:
        raise SystemExit("no episodes scored")
    mean = {k: v / scored for k, v in totals.items()}
    precheck = {
        "any_head_stable_before_descent": any_stable_raw / scored,
        "any_head_stable_after_descent": any_stable_settled / scored,
        "mean_margin_spread_across_heads": margin_spread / scored,
        "selector_agrees_with_oracle": {s: agree[s] / scored for s in SELECTORS},
        "chance_agreement": 1.0 / heads,
    }

    print(f"\n  K={heads}, {scored} validation episodes, resting window\n")
    print("  PRE-CHECK: is there admissibility diversity to select on?")
    print(f"    episodes with >=1 head stable before descent  "
          f"{precheck['any_head_stable_before_descent']:.0%}")
    print(f"    episodes with >=1 head stable after descent   "
          f"{precheck['any_head_stable_after_descent']:.0%}")
    print(f"    mean spread of per-head support margin        "
          f"{precheck['mean_margin_spread_across_heads']:.3f}")

    print(f"\n  {'arm':<24} {'error':>8} {'unstable':>9} "
          f"{'+settled':>9} {'unstable':>9} {'=oracle':>8}")
    print(f"  {'-'*24} {'-'*8} {'-'*9} {'-'*9} {'-'*9} {'-'*8}")
    labels = {"committed": "committed (baseline)", "oracle": "oracle (ceiling)",
              "random": "random head (chance)",
              "select_descent": "select: descent  [NEW]",
              "select_height": "select: height  [NEW]",
              "select_margin": "select: margin  [NEW]"}
    for arm in ARMS:
        selector = arm.replace("select_", "")
        hit = (f"{precheck['selector_agrees_with_oracle'][selector]:>7.0%}"
               if selector in SELECTORS else "      —")
        print(f"  {labels[arm]:<24} {mean[f'{arm}_error']:>7.2f}° "
              f"{mean[f'{arm}_unstable']:>8.0%} "
              f"{mean[f'{arm}_settled_error']:>8.2f}° "
              f"{mean[f'{arm}_settled_unstable']:>8.0%} {hit}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e28_energy_selector", "heads": heads, "episodes": scored,
        "steps": args.steps, "rate": args.rate,
        "precheck": precheck, "means": mean, "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    best = min(SELECTORS, key=lambda s: mean[f"select_{s}_error"])
    over_chance = mean["random_error"] - mean[f"select_{best}_error"]
    over_committed = mean["committed_error"] - mean[f"select_{best}_error"]
    remaining = mean[f"select_{best}_error"] - mean["oracle_error"]
    print(f"    best selector '{best}': {mean[f'select_{best}_error']:.2f}°")
    print(f"      vs random head (chance)  {over_chance:+.2f}°")
    print(f"      vs committed mean        {over_committed:+.2f}°")
    print(f"      left to the oracle       {remaining:.2f}°")
    if over_chance < 1.0:
        print("\n    THE PHYSICS SCORE DOES NOT SELECT. It is at chance, exactly like")
        print("    E16's learned selector. Admissibility is not the axis the heads")
        print("    differ on, so the mixture stays diagnostic and best-of-K stays")
        print("    unreachable. Selection by any means is now closed.")
    elif over_committed > 1.0:
        print("\n    PHYSICS SELECTS, AND IT BEATS THE COMMITTED MEAN. This is the first")
        print("    rule to convert the mixture's diversity into a single better pose.")
        print("    Read the oracle gap for how much is still on the table.")
    else:
        print("\n    The score beats chance but not the committed mean: the heads carry")
        print("    admissibility signal, yet averaging still wins overall. Worth pairing")
        print("    with a second score rather than deploying alone.")


if __name__ == "__main__":
    main()
