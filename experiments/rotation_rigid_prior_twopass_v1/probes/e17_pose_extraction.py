#!/usr/bin/env python3
"""E17: given K predicted poses, which SINGLE pose should we actually ship?

WHY THIS IS THE FIRST THING TO RUN
E15 established that five heads beat one by 10.15 deg on best-of-K, and E16
established that head choice is independent of the observation (0.96x chance at
near-identical starts), so the heads cover genuinely different endings rather
than different inputs.

Both of those results use best-of-K, which needs the ground truth to pick the
head. It is a diagnostic, not a predictor. Before spending weeks on a generative
head we should know what the mixture is worth when it has to COMMIT, because
E16's finding has a hard consequence: if head choice carries no information about
the input, then no learned selector can beat chance either. Committing well is
therefore a question about the GEOMETRY of collapsing K poses into one, not
about training a better chooser.

E15 measured exactly one way of committing -- the chordal mean -- and it landed
at 46.72 deg, a degree WORSE than the single-head control's 45.72. That is the
mean-collapse result. But the chordal mean is the worst available choice for a
multimodal set, precisely because it sits between the modes and corresponds to
no valid pose. Other collapses do not:

  medoid            the head closest to all the others. Approximates the
                    DOMINANT MODE rather than the centroid, so it returns a
                    pose the model actually predicted. Needs no target.
  geodesic median   the Weiszfeld/Fermat point under geodesic distance --
                    robust to outlying modes in a way the mean is not.
  confidence pick   the head whose own confidence output is highest, which
                    tests whether the model has any internal signal about which
                    of its answers to trust.
  best-of-K         oracle upper bound. NOT deployable; reported for scale.
  worst-of-K        oracle lower bound, so the spread of the K is legible.

READING IT
Compare each against the single-head control on the same episodes.

  a deployable estimator beats the control  -> the mixture is already worth
      shipping, and this is a result today rather than after R2b.
  only best-of-K beats the control          -> the diversity is real but
      uncommittable from inside the model. That is the honest case for a
      generative head evaluated distributionally, and it should be stated as
      such rather than hidden behind an oracle number.

No training. Runs on a saved mixture checkpoint in minutes.
Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .mixture_head import chordal_mean, project_to_so3

DEG = 180.0 / torch.pi
WEISZFELD_STEPS = 12


def _medoid_index(stack: Tensor, valid: Tensor) -> Tensor:
    """Index of the head closest to all others. [B,K,T,3,3] -> [B]."""
    pairwise = rotation_geodesic(stack[:, :, None], stack[:, None, :])
    weight = valid[:, None, None].to(pairwise.dtype)
    mean_distance = (pairwise * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)
    return mean_distance.sum(-1).argmin(-1)


def _geodesic_median(stack: Tensor, iterations: int = WEISZFELD_STEPS) -> Tensor:
    """Weiszfeld iteration on SO(3), per frame. [B,K,T,3,3] -> [B,T,3,3].

    Starts from the chordal mean and reweights by inverse geodesic distance, so
    a minority mode pulls the estimate far less than it pulls the mean.
    """
    current = chordal_mean(stack)
    for _ in range(iterations):
        distance = rotation_geodesic(stack, current[:, None]).clamp_min(1e-3)
        weight = (1.0 / distance)[..., None, None]
        average = (stack * weight).sum(1) / weight.sum(1).clamp_min(1e-9)
        current = project_to_so3(average)
    return current


@torch.no_grad()
def evaluate(model, batches, targets_cache, heads):
    """Mean rotation error in degrees for each way of committing to one pose."""
    model.eval()
    totals = {name: 0.0 for name in (
        "best_of_k", "worst_of_k", "chordal_mean", "medoid",
        "geodesic_median", "confidence_pick", "head_0",
    )}
    count = 0
    for batch, targets in zip(batches, targets_cache):
        output = model(**model_inputs(batch))
        stack = model.final_kabsch.stack               # [B,K,T,3,3]
        valid = targets.valid_rotation & batch["target_mask"].any(2)
        divisor = valid.sum().clamp_min(1)

        def score(rotation):
            return float(
                (rotation_geodesic(rotation, targets.rotation) * DEG * valid
                 ).sum() / divisor
            )

        per_head = (
            rotation_geodesic(stack, targets.rotation[:, None])
            * valid[:, None]
        ).sum((0, 2)) / valid[:, None].sum((0, 2)).clamp_min(1) * DEG
        totals["best_of_k"] += float(per_head.min())
        totals["worst_of_k"] += float(per_head.max())
        totals["head_0"] += float(per_head[0])
        totals["chordal_mean"] += score(chordal_mean(stack))
        totals["geodesic_median"] += score(_geodesic_median(stack))

        index = _medoid_index(stack, valid)
        totals["medoid"] += score(
            stack[torch.arange(stack.shape[0]), index]
        )

        # The head's own confidence, averaged over its active points. If this
        # ranks heads better than chance the model knows something about which
        # answer to trust; E16 predicts it does not.
        confidence = getattr(model.final_kabsch, "confidence_stack", None)
        if confidence is not None:
            # [B,K,T,N] -> mean over frames and active points, per head.
            pick = confidence.mean((2, 3)).argmax(-1)
            totals["confidence_pick"] += score(
                stack[torch.arange(stack.shape[0]), pick]
            )
        count += 1
    return {name: value / max(count, 1) for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--control", default=None,
                        help="single-head checkpoint, for the reference number")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="validation",
                        choices=("validation", "train"))
    parser.add_argument("--episodes", type=int, default=0, help="0 = all")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))

    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    heads = int(state.get("heads", 0))
    if heads < 2:
        raise SystemExit(f"--checkpoint must be a mixture; this has {heads} head(s)")
    seed_all(args.seed)
    model = build(config, device, heads, config.model.blocks)
    model.load_state_dict(state["model"])
    model.gradient_checkpointing = False

    pool = dataset(args.dataset, manifest, args.split,
                   families=("rigid",), seed=args.seed)
    chosen = range(len(pool)) if not args.episodes else range(
        min(args.episodes, len(pool))
    )
    batches, targets_cache = [], []
    for index in chosen:
        batch = to_device(pool[index], device)
        batches.append(batch)
        targets_cache.append(targets_and_stages(batch)[0])
    print(f"  {len(batches)} {args.split} episodes, K={heads}", flush=True)

    scores = evaluate(model, batches, targets_cache, heads)

    control = None
    if args.control:
        control_state = torch.load(args.control, map_location=device,
                                   weights_only=False)
        seed_all(args.seed)
        control_model = build(config, device, 1, config.model.blocks)
        control_model.load_state_dict(control_state["model"])
        control_model.gradient_checkpointing = False
        control = evaluate(control_model, batches, targets_cache, 1)["head_0"]
        print(f"  single-head control: {control:.2f} deg\n")

    order = ("best_of_k", "medoid", "geodesic_median", "confidence_pick",
             "head_0", "chordal_mean", "worst_of_k")
    deployable = {"medoid", "geodesic_median", "confidence_pick", "head_0",
                  "chordal_mean"}
    print(f"  {'estimator':>17}  {'degrees':>8}  {'vs control':>11}  {'ships?':>7}")
    print(f"  {'-'*17}  {'-'*8}  {'-'*11}  {'-'*7}")
    for name in order:
        value = scores[name]
        delta = f"{control - value:+.2f}" if control is not None else "n/a"
        print(f"  {name:>17}  {value:>8.2f}  {delta:>11}  "
              f"{'yes' if name in deployable else 'ORACLE':>7}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e17_pose_extraction",
        "question": "which single pose should a K-head mixture commit to?",
        "checkpoint": str(args.checkpoint),
        "heads": heads,
        "split": args.split,
        "episodes": len(batches),
        "single_head_control_degrees": control,
        "estimators": scores,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    if control is None:
        return
    best_deployable = min(
        (n for n in deployable if scores[n] == scores[n]), key=lambda n: scores[n]
    )
    print("\n  VERDICT")
    if scores[best_deployable] < control - 0.5:
        print(f"    '{best_deployable}' commits to {scores[best_deployable]:.2f} deg, "
              f"beating the single head by {control - scores[best_deployable]:.2f}.")
        print("    The mixture is worth shipping as it stands -- a deployable gain")
        print("    today, without waiting for a generative head.")
    else:
        print(f"    No deployable collapse beats the single head "
              f"(best is '{best_deployable}' at {scores[best_deployable]:.2f} "
              f"vs {control:.2f}).")
        print("    The diversity is real (best-of-K "
              f"{scores['best_of_k']:.2f}) but cannot be committed to from")
        print("    inside the model, exactly as E16 predicts. The honest framing is")
        print("    a DISTRIBUTION evaluated distributionally, not a point estimate.")


if __name__ == "__main__":
    main()
