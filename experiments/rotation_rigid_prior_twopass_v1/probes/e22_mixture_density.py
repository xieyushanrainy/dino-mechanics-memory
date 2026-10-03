#!/usr/bin/env python3
"""E22: stage 2 for the mixture -- turn K hypotheses into a weighted density.

WHY THIS EXISTS, AND WHAT IT CORRECTS
E15 trained K-way winner-take-all heads that beat a single head by 12 deg on
best-of-K, clearing a matched-spread null by 27.7. E17 then asked which single
pose to ship and found none better than the baseline, and I concluded the mixture
was diagnostic only.

That was the wrong target. Voronoi-WTA (Letzelter et al., ICML 2024) proves a
trained WTA model's hypotheses form a centroidal Voronoi tessellation of the
conditional distribution -- they are not candidates to choose between, they are
quantisation centroids, and the correct output is a weighted density over them.
The 2026 "Linking WTA back to GMMs" paper names our exact E17 symptom: hard
assignment yields uninformative mode probabilities, over-segments the space, and
ignores relatedness between nearby modes.

E16 still forbids predicting WHICH mode occurs (0.96x chance). It does not forbid
predicting that there are two modes and how likely each is.

WHAT THIS BUILDS

  1. MODE MERGING. Cluster the K hypotheses by geodesic proximity, so three heads
     all predicting "topples left" become one mode at 60% rather than three
     scattered poses. Weight = cluster mass, which the Voronoi result licenses:
     hypothesis density estimates conditional density.

  2. VORONOI DENSITY. A kernel per hypothesis, truncated to its own cell, giving a
     proper p(rotation | observation) and hence an NLL -- one honest number, where
     best-of-K is oracle-inflated and the committed pose is mean-deflated.

THE MEASUREMENT THAT MATTERS
The top-weighted mode is a pose the model actually predicted. The chordal mean is
an average of several, which is why it lands on an object balanced on its edge.
So the prediction is: the top mode is far more PLAUSIBLE (hull margin, unstable
rest) while being no better on mean angular error -- E16 guarantees the latter.
That is the impossible-balance problem this whole line of work started from,
addressed by the model committing to something real rather than by a projection
patching the output afterwards.

Registered in advance so this file can be wrong:
  * top-mode angular error ~ the single-head baseline, NOT better
  * top-mode unstable-rest fraction MUCH lower than the chordal mean's
  * merged modes noticeably fewer than K
No training; runs on the E15/stage-2 checkpoints. Sealed test is never touched.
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
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from experiments.angular_contact_expert_v1.support_polygon import (
    DEGENERATE_MARGIN, frame_margin,
)

from .e15_mixture_head import build, to_device
from .mixture_head import chordal_mean

DEG = 180.0 / torch.pi
# Two hypotheses closer than this are the same physical outcome, not two.
MERGE_DEGREES = 25.0
# Resting-pose window: the last frames, where plausibility is judged.
REST_WINDOW = 10


def merge_modes(stack: torch.Tensor, valid: torch.Tensor,
                threshold: float = MERGE_DEGREES) -> tuple[list[list[int]], torch.Tensor]:
    """Greedy agglomeration of hypotheses by mean geodesic distance.

    Returns the clusters and their weights (cluster mass / K). Greedy rather than
    optimal on purpose: with K <= 8 the result is stable, and a heavier method
    would add a tuning surface for no measurable gain.
    """
    heads = stack.shape[1]
    weight = valid.to(stack.dtype)
    pairwise = torch.zeros(heads, heads, device=stack.device, dtype=stack.dtype)
    for a in range(heads):
        for b in range(a + 1, heads):
            distance = (
                rotation_geodesic(stack[:, a], stack[:, b]) * weight
            ).sum() / weight.sum().clamp_min(1) * DEG
            pairwise[a, b] = pairwise[b, a] = distance

    clusters: list[list[int]] = [[index] for index in range(heads)]
    while len(clusters) > 1:
        best, pair = float("inf"), None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                linkage = max(
                    float(pairwise[a, b])
                    for a in clusters[i] for b in clusters[j]
                )
                if linkage < best:
                    best, pair = linkage, (i, j)
        if best > threshold or pair is None:
            break
        i, j = pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)
    weights = torch.tensor(
        [len(c) / heads for c in clusters], device=stack.device, dtype=stack.dtype,
    )
    return clusters, weights


def cluster_representative(stack: torch.Tensor, members: list[int]) -> torch.Tensor:
    """The member closest to its cluster's others -- a real hypothesis, not a mean."""
    if len(members) == 1:
        return stack[:, members[0]]
    best, choice = float("inf"), members[0]
    for candidate in members:
        total = sum(
            float(rotation_geodesic(stack[:, candidate], stack[:, other]).mean())
            for other in members if other != candidate
        )
        if total < best:
            best, choice = total, candidate
    return stack[:, choice]


def voronoi_nll(stack: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor,
                bandwidth_degrees: float) -> float:
    """Negative log-likelihood of the truth under a Voronoi-WTA kernel density.

    A kernel sits on each hypothesis and is truncated to its own Voronoi cell, so
    the truth is scored only by the hypothesis that owns it -- which is what makes
    the estimator consistent with how WTA trained the heads. Uniform mixture
    weights, since cluster mass is reported separately.
    """
    heads = stack.shape[1]
    scale = bandwidth_degrees / DEG
    distance = rotation_geodesic(stack, truth[:, None])            # [B,K,T]
    # Truncation to the owning cell = take the nearest hypothesis per frame.
    nearest = distance.amin(1)
    # von Mises-Fisher-like kernel on SO(3), normalised by the cell count.
    log_density = -0.5 * (nearest / scale) ** 2 - math.log(heads) - 3 * math.log(scale)
    weight = valid.to(stack.dtype)
    return float(-(log_density * weight).sum() / weight.sum().clamp_min(1))


def plausibility(position: torch.Tensor, com: torch.Tensor, radius: torch.Tensor,
                 point_mask: torch.Tensor, plane: np.ndarray,
                 window: int = REST_WINDOW) -> tuple[float, float]:
    """Mean hull margin over the resting window, and the unstable fraction.

    Negative margin means the centre of mass projects inside the contact
    footprint, i.e. a pose a rigid body can actually hold.
    """
    frames = position.shape[1]
    start = max(frames - window, 0)
    mask = point_mask[0].detach().cpu().numpy().astype(bool)
    positions = position[0].detach().cpu().numpy()
    centres = com[0].detach().cpu().numpy()
    radius_value = float(radius[0])
    margins = []
    for frame in range(start, frames):
        value, _ = frame_margin(
            positions[frame], centres[frame], mask, plane, radius_value,
        )
        margins.append(value)
    margins = np.array(margins)
    return float(margins.mean()), float((margins > 0).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--control", default=None,
                        help="single-head checkpoint, for the reference error")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--merge-degrees", type=float, default=MERGE_DEGREES)
    parser.add_argument("--bandwidth", type=float, default=25.0,
                        help="kernel width in degrees for the density")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))

    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    heads = int(state.get("heads", 0))
    if heads < 2:
        raise SystemExit(f"--checkpoint must be a mixture; this has {heads} head(s)")
    seed_all(args.seed)
    model = build(config, device, heads, config.model.blocks, "kabsch")
    model.load_state_dict(state["model"], strict=True)
    model.gradient_checkpointing = False
    model.eval()
    print(f"  K={heads} checkpoint from step {state.get('step')}", flush=True)

    control = None
    if args.control:
        control_state = torch.load(args.control, map_location=device,
                                   weights_only=False)
        seed_all(args.seed)
        control = build(config, device, 1, config.model.blocks, "kabsch")
        control.load_state_dict(control_state["model"], strict=True)
        control.gradient_checkpointing = False
        control.eval()

    pool = dataset(args.dataset, manifest, "validation", families=("rigid",),
                   seed=args.seed)
    count = min(args.episodes, len(pool))
    stride = max(len(pool) // count, 1)

    totals = {k: 0.0 for k in (
        "top_mode", "chordal_mean", "best_of_k", "single_head",
        "modes", "top_weight", "nll",
        "margin_top", "margin_mean", "unstable_top", "unstable_mean",
    )}
    scored = 0
    with torch.no_grad():
        for index in range(0, len(pool), stride):
            if scored >= count:
                break
            batch = to_device(pool[index], device)
            targets, _ = targets_and_stages(batch)
            boundaries = (
                {k: batch[k] for k in BOUNDARY_KEYS}
                if all(k in batch for k in BOUNDARY_KEYS)
                else floor_as_boundary(batch["floor_z"])
            )
            output = model(**model_inputs(batch))
            stack = model.final_kabsch.stack                        # [B,K,T,3,3]
            valid = targets.valid_rotation & batch["target_mask"].any(2)
            if not bool(valid.any()):
                continue
            divisor = valid.sum().clamp_min(1)

            def angular(rotation):
                return float(
                    (rotation_geodesic(rotation, targets.rotation) * DEG * valid
                     ).sum() / divisor
                )

            clusters, weights = merge_modes(stack, valid, args.merge_degrees)
            order = int(torch.argmax(weights))
            top = cluster_representative(stack, clusters[order])
            mean_pose = chordal_mean(stack)

            per_head = (
                rotation_geodesic(stack, targets.rotation[:, None]) * valid[:, None]
            ).sum((0, 2)) / valid[:, None].sum((0, 2)).clamp_min(1) * DEG

            totals["top_mode"] += angular(top)
            totals["chordal_mean"] += angular(mean_pose)
            totals["best_of_k"] += float(per_head.min())
            totals["modes"] += len(clusters)
            totals["top_weight"] += float(weights[order])
            totals["nll"] += voronoi_nll(stack, targets.rotation, valid,
                                         args.bandwidth)
            if control is not None:
                control(**model_inputs(batch))
                totals["single_head"] += angular(
                    control.final_kabsch.stack[:, 0]
                )

            # Plausibility of the two candidate single poses.
            shape, observed_com, radius = centered_reference(
                batch["x1"], batch["input_mask"],
            )
            normal = torch.nn.functional.normalize(
                boundaries["boundary_normal"], dim=-1, eps=1e-8,
            )
            plane = normal[0, 0].detach().cpu().numpy()
            for label, rotation in (("top", top), ("mean", mean_pose)):
                position = output.com[:, :, None] + torch.einsum(
                    "bni,btij->btnj", shape, rotation,
                )
                margin, unstable = plausibility(
                    position, output.com, radius, batch["input_mask"], plane,
                )
                totals[f"margin_{label}"] += margin
                totals[f"unstable_{label}"] += unstable
            scored += 1
            if scored % 32 == 0:
                print(f"    scored {scored}", flush=True)

    mean = {k: v / max(scored, 1) for k, v in totals.items()}
    print(f"\n  {scored} validation episodes, K={heads}\n")
    print(f"  {'ANGULAR ERROR':<30} {'degrees':>9}")
    print(f"  {'-'*30} {'-'*9}")
    print(f"  {'best-of-K (oracle)':<30} {mean['best_of_k']:>8.2f}")
    if control is not None:
        print(f"  {'single head (baseline)':<30} {mean['single_head']:>8.2f}")
    print(f"  {'top-weighted mode  [NEW]':<30} {mean['top_mode']:>8.2f}")
    print(f"  {'chordal mean':<30} {mean['chordal_mean']:>8.2f}")

    print(f"\n  {'PLAUSIBILITY (resting window)':<30} {'margin':>9} {'unstable':>9}")
    print(f"  {'-'*30} {'-'*9} {'-'*9}")
    print(f"  {'top-weighted mode  [NEW]':<30} {mean['margin_top']:>9.3f} "
          f"{mean['unstable_top']:>8.1%}")
    print(f"  {'chordal mean':<30} {mean['margin_mean']:>9.3f} "
          f"{mean['unstable_mean']:>8.1%}")

    print(f"\n  {'DISTRIBUTION':<30}")
    print(f"  {'-'*30}")
    print(f"  {'merged modes (of K)':<30} {mean['modes']:>8.2f}")
    print(f"  {'top mode weight':<30} {mean['top_weight']:>8.1%}")
    print(f"  {'Voronoi-WTA NLL':<30} {mean['nll']:>8.3f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e22_mixture_density",
        "heads": heads, "episodes": scored,
        "merge_degrees": args.merge_degrees, "bandwidth": args.bandwidth,
        "means": mean, "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    improvement = mean["unstable_mean"] - mean["unstable_top"]
    if improvement > 0.05:
        print(f"    The top-weighted mode is MORE PLAUSIBLE than the mean: "
              f"unstable rest")
        print(f"    {mean['unstable_mean']:.1%} -> {mean['unstable_top']:.1%} "
              f"({improvement:+.1%}), at an angular cost of "
              f"{mean['top_mode'] - mean['chordal_mean']:+.2f} deg.")
        print("    Committing to a real hypothesis rather than an average is what")
        print("    fixes the impossible-balance poses -- the model doing it, not a")
        print("    projection patching the output afterwards.")
    elif improvement < -0.05:
        print(f"    The mean is more plausible than the top mode "
              f"({mean['unstable_mean']:.1%} vs {mean['unstable_top']:.1%}).")
        print("    That contradicts the registered prediction and needs explaining")
        print("    before any of this is reported.")
    else:
        print(f"    No plausibility difference ({mean['unstable_mean']:.1%} vs "
              f"{mean['unstable_top']:.1%}).")
        print("    The registered prediction fails: committing to a real hypothesis")
        print("    is not what makes a pose supportable, and the deterministic")
        print("    projection remains the only thing that does.")


if __name__ == "__main__":
    main()
