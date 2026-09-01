#!/usr/bin/env python3
"""E8: does a similar observation imply a similar rotation outcome?

This is the go/no-go for a generative (diffusion) trunk. That direction only
pays off if the target is genuinely multimodal *in this dataset* -- if two
near-identical observations lead to near-identical outcomes, a diffusion model
will learn a sharp unimodal distribution and reproduce the same hedge a
deterministic model finds, at far greater cost.

Method, no training:

  * describe each episode by what the model can actually observe at inference --
    linear velocity, angular velocity and boundary gap, all radius-normalised
    and then standardised across the dataset;
  * pair episodes that share a UID and environment, so the object and the scene
    geometry are identical and only the launch condition differs;
  * for each pair, measure observation distance and outcome divergence (mean
    geodesic angle between the two ground-truth rotation trajectories);
  * bin by observation distance and report divergence per bin, split into
    pre-contact and post-contact frames.

Reading the result:

  * divergence rising from ~0 as observation distance grows  -> the observation
    determines the outcome; the mapping is close to deterministic and diffusion
    buys little.
  * divergence large and roughly FLAT even at the smallest observation
    distances -> nearly identical starts produce different endings; the target
    is multimodal and a distributional model is well motivated. The intercept at
    distance ~0 is the irreducible spread a generative model would have to
    represent, and is the number worth quoting.

Ground truth only; no model is loaded. Validation and train splits are allowed
(both are non-sealed); the sealed test is never opened.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.contact_corrector import point_plane_distance
from dino_mechanics_memory.data import dataset, load_manifest, targets_and_stages
from dino_mechanics_memory.model import centered_reference

from ..model import _masked_step_rotation

DEG = 180.0 / torch.pi
CONTACT_THRESHOLD = 0.02
DISTANCE_BINS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, float("inf"))


def first_contact(target, target_mask, radius, boundary_point,
                  boundary_normal, boundary_mask) -> int:
    distance = point_plane_distance(
        target, boundary_point, F.normalize(boundary_normal, dim=-1, eps=1e-8),
    )
    valid = target_mask[..., None] & boundary_mask[:, None, None, :]
    nearest = distance.masked_fill(~valid, torch.inf).amin((2, 3)) / radius[:, None]
    touching = (nearest <= CONTACT_THRESHOLD)[0]
    hits = torch.nonzero(touching)
    return int(hits[0]) if hits.numel() else int(touching.shape[0])


def describe(sample) -> dict:
    """Observation descriptor and ground-truth rotation trajectory for one episode."""
    batch = {
        key: (value[None] if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }
    targets, _ = targets_and_stages(batch)
    _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
    mask = batch["input_mask"]
    centre0 = (batch["x0"] * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
    centre1 = (batch["x1"] * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
    velocity = (centre1 - centre0) / radius[:, None]
    step = _masked_step_rotation(batch["x0"], batch["x1"], mask)
    omega = rotation_geodesic(
        torch.eye(3, dtype=step.dtype).expand_as(step), step,
    )
    axis = (step - step.transpose(-1, -2))[:, [2, 0, 1], [1, 2, 0]]
    gap = (centre1[..., 2:3] - batch["floor_z"][:, None]) / radius[:, None]
    descriptor = torch.cat((velocity, axis * omega[:, None], gap), -1)[0]

    boundaries = {
        key: batch[key] for key in
        ("boundary_point", "boundary_normal", "boundary_mask")
    }
    contact = first_contact(
        batch["target"], batch["target_mask"], radius,
        boundaries["boundary_point"], boundaries["boundary_normal"],
        boundaries["boundary_mask"],
    )
    return {
        "uid": sample.get("uid", "unknown"),
        "environment": sample.get("environment", "floor"),
        "family": sample["family"],
        "descriptor": descriptor,
        "rotation": targets.rotation[0],
        "valid": targets.valid_rotation[0],
        "contact": contact,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True)
    # "both" pools train and validation. Neither is sealed, and pooling matters:
    # the conclusion rests on the smallest observation-distance bin, which is
    # sparse on validation alone (~6 rollouts per UID per environment).
    parser.add_argument("--split", default="both",
                        choices=("validation", "train", "both"))
    parser.add_argument("--family", default="rigid",
                        choices=("rigid", "soft_body", "all"))
    parser.add_argument("--max-episodes", type=int, default=0,
                        help="0 uses the whole split")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    families = None if args.family == "all" else (args.family,)
    splits = ("train", "validation") if args.split == "both" else (args.split,)
    records = []
    for split in splits:
        episodes = dataset(args.dataset, manifest, split,
                           families=families, seed=42)
        print(f"loading {split} ...", flush=True)
        for index, sample in enumerate(episodes):
            if args.max_episodes and len(records) >= args.max_episodes:
                break
            record = describe(sample)
            record["split"] = split
            records.append(record)
            if len(records) % 100 == 0:
                print(f"  described {len(records)}", flush=True)
    if len(records) < 2:
        raise SystemExit("need at least two episodes")

    # Standardise the descriptor so each channel contributes comparably.
    stacked = torch.stack([r["descriptor"] for r in records])
    scale = stacked.std(0).clamp_min(1e-6)
    for record in records:
        record["descriptor"] = record["descriptor"] / scale

    # Group by object AND scene AND split: pairing across splits would compare
    # episodes the model saw with episodes it did not, which is irrelevant here
    # (this probe never loads a model) but keeps the grouping physically clean.
    groups = defaultdict(list)
    for record in records:
        groups[(record["uid"], record["environment"], record["split"])].append(record)

    bins = defaultdict(lambda: defaultdict(list))
    pair_count = 0
    for group in groups.values():
        for a, b in combinations(group, 2):
            observation = float(
                torch.linalg.vector_norm(a["descriptor"] - b["descriptor"])
            )
            valid = a["valid"] & b["valid"]
            if not bool(valid.any()):
                continue
            divergence = rotation_geodesic(a["rotation"], b["rotation"]) * DEG
            frames = torch.arange(divergence.shape[0])
            pre = valid & (frames < min(a["contact"], b["contact"]))
            post = valid & (frames >= max(a["contact"], b["contact"]))
            label = next(
                f"{low}-{high}" for low, high in
                zip(DISTANCE_BINS, DISTANCE_BINS[1:])
                if low <= observation < high
            )
            bins[label]["observation"].append(observation)
            bins[label]["all"].append(float(divergence[valid].mean()))
            if bool(pre.any()):
                bins[label]["pre"].append(float(divergence[pre].mean()))
            if bool(post.any()):
                bins[label]["post"].append(float(divergence[post].mean()))
            pair_count += 1

    # Cross-UID pairs are an upper reference: unrelated objects and conditions.
    reference = []
    for a, b in combinations(records[:: max(len(records) // 40, 1)], 2):
        if a["uid"] == b["uid"]:
            continue
        valid = a["valid"] & b["valid"]
        if bool(valid.any()):
            reference.append(float(
                (rotation_geodesic(a["rotation"], b["rotation"]) * DEG)[valid].mean()
            ))

    report = {
        "probe": "e8_outcome_divergence",
        "split": args.split,
        "family": args.family,
        "sealed_test_used": False,
        "episodes": len(records),
        "episodes_by_split": {
            s: sum(1 for r in records if r["split"] == s) for s in splits
        },
        "within_uid_pairs": pair_count,
        "unrelated_pair_divergence": (
            sum(reference) / len(reference) if reference else None
        ),
        "bins": {
            label: {
                "pairs": len(values["all"]),
                "mean_observation_distance": (
                    sum(values["observation"]) / len(values["observation"])
                ),
                **{
                    phase: (sum(values[phase]) / len(values[phase]))
                    for phase in ("all", "pre", "post") if values[phase]
                },
            }
            for label, values in bins.items() if values["all"]
        },
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n{len(records)} episodes, {pair_count} within-UID pairs")
    if report["unrelated_pair_divergence"] is not None:
        print(f"unrelated-pair divergence (upper reference): "
              f"{report['unrelated_pair_divergence']:.1f} deg")
    print(f"\n{'obs distance bin':>18} {'pairs':>7} {'mean obs':>9} "
          f"{'all':>8} {'pre':>8} {'post':>8}   (divergence, deg)")
    print("-" * 70)
    for low, high in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
        label = f"{low}-{high}"
        row = report["bins"].get(label)
        if not row:
            continue
        nan = float("nan")
        print(f"{label:>18} {row['pairs']:>7} {row['mean_observation_distance']:>9.2f} "
              f"{row.get('all', nan):>8.1f} {row.get('pre', nan):>8.1f} "
              f"{row.get('post', nan):>8.1f}")
    print("\nread: post-contact divergence in the SMALLEST bin is the irreducible")
    print("spread. Near the unrelated-pair reference => multimodal, diffusion")
    print("motivated. Near zero => deterministic mapping, diffusion buys little.")


if __name__ == "__main__":
    main()
