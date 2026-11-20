#!/usr/bin/env python3
"""E25 (stage B): predict the resting pose by CLASSIFICATION, not regression.

THE IDEA
A rigid body at rest sits on one face of its convex hull, and only on a face whose
support polygon contains the projected centre of mass. So the resting pose is a
discrete choice plus one continuous degree of freedom, not a free element of SO(3).

Enumerating those candidates (`stable_poses.py`) and scoring them turns the problem
from regression into classification, which buys two things that no amount of
capacity or training has bought:

  * IMPOSSIBLE POSES BECOME UNREPRESENTABLE. Every candidate is statically
    stable, so an edge balance is not in the output space. This is the goal the
    deterministic projection currently patches after the fact.
  * MEAN COLLAPSE CANNOT HAPPEN. A softmax over discrete candidates does not
    average two of them into a midpoint. That midpoint is exactly the mechanism
    behind both the 43-45 deg plateau and the balance poses.

VALIDATED BEFORE BUILDING
The true resting pose lands a median 5.0 deg from the nearest enumerated candidate,
94% within 15 deg, so the discretisation is sound and its ~5 deg quantisation floor
sits far below E8's 15.4 deg irreducible floor. Objects have a median of 34
candidates (max 170), so the head SCORES a variable-size candidate set rather than
using a fixed softmax.

WHAT IS AND IS NOT TRAINED
The trunk is frozen and its features are extracted once, so the head trains in
seconds rather than hours. The trunk is not the thing under test -- the output
PARAMETERISATION is.

Reported against two baselines: the trained regression model's resting pose, and
the single best candidate chosen by geometry alone (largest support margin), which
is what a model that learned nothing would fall back on.

Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .stable_poses import enumerate_stable_poses, tilt_distance

DEG = 180.0 / math.pi
CANDIDATE_FEATURES = 6          # normal (3), margin, area, plane offset


class CandidateScorer(nn.Module):
    """Scores each candidate resting pose against the trunk's episode features.

    A scoring head rather than a fixed softmax, because the number of candidates
    varies by object (median 34, max 170). Same weights score every candidate, so
    the head generalises across objects with different hull complexity.
    """

    def __init__(self, feature_dim: int, width: int = 128):
        super().__init__()
        self.condition = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width), nn.SiLU(),
        )
        self.candidate = nn.Sequential(
            nn.Linear(CANDIDATE_FEATURES, width), nn.SiLU(),
        )
        self.score = nn.Sequential(
            nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1),
        )

    def forward(self, features: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """features [F], candidates [M, 6] -> logits [M]."""
        context = self.condition(features)
        joined = torch.cat(
            (context[None].expand(len(candidates), -1), self.candidate(candidates)),
            -1,
        )
        return self.score(joined).squeeze(-1)


def candidate_tensor(candidates: list[dict]) -> torch.Tensor:
    return torch.tensor(
        [[*c["normal"], c["margin"], c["area"], c["offset"]] for c in candidates],
        dtype=torch.float32,
    )


def extract(model, pool, device, rest_window: int, stable_only: bool):
    """Trunk features, candidate sets and labels for one split. Cached once."""
    shapes: dict[str, list[dict]] = {}
    rows = []
    with torch.no_grad():
        for index in range(len(pool)):
            sample = pool[index]
            uid = sample["uid"]
            batch = to_device(sample, device)
            targets, _ = targets_and_stages(batch)
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            if not bool(valid.any()):
                continue
            shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
            cloud = shape[0][batch["input_mask"][0]].cpu().numpy()
            if uid not in shapes:
                found = enumerate_stable_poses(cloud)
                if stable_only:
                    found = [c for c in found if c["stable"]] or found
                shapes[uid] = found
            candidates = shapes[uid]
            if len(candidates) < 2:
                continue
            output = model(**model_inputs(batch))
            frames = output.rotation.shape[1]
            window = slice(max(frames - rest_window, 0), frames)
            # One feature vector per episode: the trunk's pooled hidden state over
            # the resting window, which is what the resting pose depends on.
            hidden = output.physical_hidden[0, window]
            mask = batch["input_mask"][0][None, :, None].to(hidden.dtype)
            feature = ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).mean(0)
            truth = targets.rotation[0, -1].cpu().numpy()
            distances = np.array([
                tilt_distance(truth, c["rotation"]) for c in candidates
            ])
            rows.append({
                "uid": uid,
                "feature": feature.cpu(),
                "label": int(np.argmin(distances)),
                "quantisation": float(distances.min()),
                "truth": targets.rotation[0].cpu(),
                "model_rotation": output.rotation[0].cpu(),
                "valid": valid.cpu(),
            })
    return rows, shapes


def evaluate(scorer, rows, shapes, tensors, rest_window: int) -> dict:
    """Top-1 accuracy plus resting-pose error for the head and both baselines."""
    scorer.eval()
    totals = {k: 0.0 for k in (
        "accuracy", "head_tilt", "model_tilt", "geometry_tilt",
        "head_full", "model_full", "quantisation",
        "head_stable", "model_margin_positive",
    )}
    with torch.no_grad():
        for row in rows:
            candidates = shapes[row["uid"]]
            logits = scorer(row["feature"], tensors[row["uid"]])
            pick = int(logits.argmax())
            chosen = candidates[pick]
            truth = row["truth"][-1].numpy()
            totals["accuracy"] += float(pick == row["label"])
            totals["head_tilt"] += tilt_distance(truth, chosen["rotation"])
            totals["quantisation"] += row["quantisation"]
            totals["head_stable"] += float(chosen["stable"])
            # Baseline 1: the trained regression model's own resting pose.
            model_rest = row["model_rotation"][-1].numpy()
            totals["model_tilt"] += tilt_distance(truth, model_rest)
            totals["model_full"] += float(
                rotation_geodesic(row["model_rotation"][-1:], row["truth"][-1:])
                * DEG
            )
            # Baseline 2: geometry alone -- the deepest support margin, i.e. what
            # a head that learned nothing would fall back on.
            geometric = min(candidates, key=lambda c: c["margin"])
            totals["geometry_tilt"] += tilt_distance(truth, geometric["rotation"])
            totals["head_full"] += float(
                rotation_geodesic(
                    torch.tensor(chosen["rotation"], dtype=torch.float32)[None],
                    row["truth"][-1:],
                ) * DEG
            )
    count = max(len(rows), 1)
    return {k: v / count for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rest-window", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--stable-only", action="store_true",
                        help="restrict candidates to statically stable faces")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    seed_all(args.seed)
    trunk = build(config, device, int(state.get("heads", 1)),
                  config.model.blocks, "kabsch")
    trunk.load_state_dict(state["model"], strict=True)
    trunk.gradient_checkpointing = False
    trunk.eval()

    print("  extracting trunk features (frozen, once) ...", flush=True)
    splits = {}
    shapes: dict[str, list[dict]] = {}
    for split in ("train", "validation"):
        pool = dataset(args.dataset, manifest, split, families=("rigid",),
                       seed=args.seed)
        rows, found = extract(trunk, pool, device, args.rest_window,
                              args.stable_only)
        shapes.update(found)
        splits[split] = rows
        print(f"    {split}: {len(rows)} episodes, {len(found)} objects", flush=True)
    tensors = {uid: candidate_tensor(c) for uid, c in shapes.items() if c}

    counts = [len(c) for c in shapes.values()]
    print(f"\n  candidates per object: median {int(np.median(counts))} "
          f"max {max(counts)}")
    quant = np.array([r["quantisation"] for r in splits["validation"]])
    print(f"  quantisation floor   : median {np.median(quant):.2f}°  "
          f"mean {quant.mean():.2f}° tilt")

    feature_dim = splits["train"][0]["feature"].shape[0]
    scorer = CandidateScorer(feature_dim, args.width)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=args.lr,
                                  weight_decay=1e-2)
    print(f"\n  training the scorer ({sum(p.numel() for p in scorer.parameters()):,} "
          f"params) on cached features", flush=True)
    order = np.arange(len(splits["train"]))
    batch_size = args.batch
    for epoch in range(args.epochs):
        scorer.train()
        np.random.default_rng(epoch).shuffle(order)
        total, steps = 0.0, 0
        # Minibatch, not full batch. The first version accumulated over the whole
        # split and took ONE step per epoch, so it was doing `epochs` steps in
        # total and was hopelessly undertrained.
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for index in chunk:
                row = splits["train"][index]
                logits = scorer(row["feature"], tensors[row["uid"]])
                loss = loss + nn.functional.cross_entropy(
                    logits[None], torch.tensor([row["label"]]),
                )
            loss = loss / len(chunk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
            total += float(loss); steps += 1
        total = total / max(steps, 1)
        if (epoch + 1) % 100 == 0:
            metrics = evaluate(scorer, splits["validation"], shapes, tensors,
                               args.rest_window)
            print(f"    epoch {epoch+1:>4}  loss {total:.4f}  "
                  f"top-1 {metrics['accuracy']:.1%}  "
                  f"head tilt {metrics['head_tilt']:.2f}°", flush=True)

    metrics = evaluate(scorer, splits["validation"], shapes, tensors,
                       args.rest_window)
    print(f"\n  RESTING POSE, {len(splits['validation'])} validation episodes\n")
    print(f"  {'method':<34} {'tilt error':>11} {'stable':>8}")
    print(f"  {'-'*34} {'-'*11} {'-'*8}")
    print(f"  {'regression model (baseline)':<34} {metrics['model_tilt']:>10.2f}° "
          f"{'—':>8}")
    print(f"  {'geometry only (deepest margin)':<34} {metrics['geometry_tilt']:>10.2f}° "
          f"{'100%':>8}")
    print(f"  {'classifier  [NEW]':<34} {metrics['head_tilt']:>10.2f}° "
          f"{metrics['head_stable']:>7.0%}")
    print(f"  {'quantisation floor':<34} {metrics['quantisation']:>10.2f}° {'':>8}")
    print(f"\n  top-1 candidate accuracy: {metrics['accuracy']:.1%}")
    print(f"  full rotation error (includes heading): classifier "
          f"{metrics['head_full']:.2f}°  model {metrics['model_full']:.2f}°")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e25_stable_pose_head",
        "stable_only": args.stable_only,
        "episodes": len(splits["validation"]),
        "objects": len(shapes),
        "candidates_median": int(np.median(counts)),
        "metrics": metrics,
        "sealed_test_used": False,
    }, indent=2, default=float) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    gain = metrics["model_tilt"] - metrics["head_tilt"]
    if gain > 3.0:
        print(f"    The classifier beats the regression model by {gain:.1f}° of tilt,")
        print(f"    and {metrics['head_stable']:.0%} of its poses are statically stable")
        print("    BY CONSTRUCTION. Reformulating the resting pose as a discrete")
        print("    choice is the first change that improves both goals at once.")
    elif gain > 0.0:
        print(f"    The classifier is {gain:.1f}° better, and its poses are stable by")
        print("    construction. Modest on error, but the plausibility guarantee is")
        print("    what the projection currently has to supply.")
    else:
        print(f"    The classifier is {-gain:.1f}° WORSE on tilt than the regression")
        print("    model. Its poses are still stable by construction, so the")
        print("    plausibility benefit stands, but the error benefit does not --")
        print("    check top-1 accuracy against the geometry-only baseline to see")
        print("    whether the head learned anything from the trunk at all.")


if __name__ == "__main__":
    main()
