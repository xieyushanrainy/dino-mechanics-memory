#!/usr/bin/env python3
"""E30: a circular head on HEADING, the axis stage A showed we fail worst at.

WHAT STAGE A FOUND, AND WHY IT POINTS HERE
Splitting the resting error into tilt (which way is down) and heading (spin about
the vertical):

                   model error at rest   irreducible floor   ratio
    tilt                    36.38 deg           15.45 deg     2.4x
    heading                 27.36 deg            4.41 deg     6.2x

Heading contributes only 26% of the irreducible floor yet the model sits 6.2x above
it. Heading is the MORE determined axis and the model fails at it worse. The pair of
numbers that explains why: resting heading has a circular concentration of 0.101
across the dataset -- essentially uniform -- while being pinned to 4.4 deg given a
near-identical history. Marginally uniform, conditionally sharp. That is the worst
possible target for a pointwise regression head (there is no meaningful average
heading to collapse onto) and the natural target for a circular one.

THE TARGET, IN CLOSED FORM
Rather than re-parameterise the whole pose, this predicts a RESIDUAL heading
correction to the model's own output, so it can only add information. Among all
rotations about the world vertical, the one that best aligns the prediction with the
truth has a closed form. With M = R_pred^T R_true and a post-rotation about z (row
convention, p' = p @ R, so a world-frame turn multiplies on the right):

    trace(R_z(phi)^T M) = cos(phi)(M00 + M11) + sin(phi)(M01 - M10) + M22
    phi* = atan2(M01 - M10, M00 + M11)

phi* is a genuine circular variable and applying it is a measurable error reduction.

ARMS -- the two controls are what make this readable
  model        no correction (baseline)
  oracle       apply phi* exactly -- the CEILING of heading correction, and a direct
               test of stage A's claim about how much heading is worth
  bins         36-bin classifier over the circle, von Mises soft labels      [NEW]
  regress      predict (cos phi, sin phi) and renormalise -- the CONTROL that
               separates "discreteness matters" from "targeting heading matters"
  constant     the single best phi on the TRAIN split, applied everywhere -- the
               dataset-prior control. Non-negotiable after E16: a rule that merely
               reproduces the marginal mode can look like a predictor.

Binning costs almost nothing here: 10 deg bins give ~2.9 deg mean quantisation
error, below the 4.41 deg irreducible floor. This is unlike stage B, whose 19.6 deg
floor came from a coarse CANDIDATE SET rather than from discretisation itself.

SYMMETRY IS REPORTED, NOT ASSUMED AWAY -- AND ONLY THE KIND THAT MATTERS
For a body that is rotationally symmetric about its resting axis, heading is
physically unresolvable and phi* is arbitrary noise.

The distinction that matters is continuous versus discrete symmetry, and a first
version of this score got it wrong. It took the smallest surface change over ALL
turns, which flagged a brick (2-fold about its resting axis, score 0.007) as harder
than a rotationally sampled ring (0.084). But a DISCRETE n-fold symmetry does not
make the target noise: it makes phi* multi-valued with equally good answers, which a
classifier represents perfectly well and which costs nothing in geodesic error. Only
CONTINUOUS symmetry leaves heading genuinely free.

So the score measures the surface change under SMALL turns (10-20 deg) about the
resting axis, as a 90th-percentile point-to-set distance normalised by the cloud's own
point spacing.

ITS LIMITS, MEASURED. Validated on known shapes it separates only the extremes: a
rotationally sampled cylinder scores 0.000 and a tetrahedron 17.9, but a brick reads
0.70 at 288 points and 1.71 at 1800, and 600 randomly sampled points on a sphere read
1.42 when the true answer is zero. The middle of the range is sampling resolution, not
symmetry. Four earlier attempts at symmetry DETECTION in this project failed for
related reasons and E23 abandoned it for direct surface comparison, so this score is
not pushed further.

It is therefore used as a MEDIAN SPLIT rather than against an absolute threshold: the
more-resolvable half of the validation episodes versus all of them. That needs no
calibrated cut-off and survives the sampling problem. It uses the ground-truth resting
axis, so it is an analysis-side stratification, never an input to the head.

WHICH FEATURE THE HEAD SEES, AND WHY IT IS A SEPARATE QUESTION
The default feature is the trunk's hidden state mean-pooled over points and over the
resting window. Pooling over points is close to orientation-blind -- it discards
which point is where -- so a head that fails on it has not shown that heading is
unlearnable, only that it is absent from THAT summary. `--feature` therefore also
offers the model's own predicted resting rotation (9 numbers, the pose whose heading
is being corrected) on its own or concatenated. Both are reconstructed from the same
cache, so the comparison costs nothing.

Trunk frozen, features cached once. Sealed test is never touched.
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

DEG = 180.0 / math.pi
UP = np.array([0.0, 0.0, 1.0])
ARMS = ("model", "oracle", "bins", "regress", "constant")


def best_heading(predicted: np.ndarray, truth: np.ndarray) -> float:
    """phi* : the heading turn about world-up that best aligns prediction to truth."""
    m = predicted.T @ truth
    return float(math.atan2(m[0, 1] - m[1, 0], m[0, 0] + m[1, 1]))


def heading_rotation(phi: float) -> np.ndarray:
    """Row-convention rotation about world-up by phi."""
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def circular_mean(angles: np.ndarray) -> float:
    return float(math.atan2(np.sin(angles).mean(), np.cos(angles).mean()))


SMALL_TURNS = (10.0, 15.0, 20.0)
QUANTILE = 0.9


def symmetry_score(cloud: np.ndarray, rotation: np.ndarray,
                   sample: int = 256) -> float:
    """Surface change under SMALL turns about the body's resting axis, in radii.

    Near zero means the body is CONTINUOUSLY symmetric about the axis it rests on,
    so heading is physically unresolvable and phi* is noise. Deliberately restricted
    to small turns: a discrete n-fold symmetry (a brick, a hexagonal prism) leaves
    phi* multi-valued but every value equally correct, which costs nothing, whereas
    scoring over all turns would flag those bodies as unresolvable. Verified on a
    rotationally sampled cylinder, a brick and a tetrahedron.
    """
    axis = UP @ rotation.T                      # body direction pointing up at rest
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    if len(cloud) > sample:
        step = len(cloud) // sample
        cloud = cloud[::step][:sample]
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    outer = np.outer(axis, axis)
    # Normalise by the cloud's OWN point spacing. Without this the score is
    # inflated by sparse sampling: turning a set of 500 random points on a sphere
    # moves each one away from any near neighbour, so a perfectly symmetric body
    # reads as asymmetric. Dividing by the mean nearest-neighbour distance asks the
    # only answerable question -- is the change under a small turn bigger than the
    # resolution of the sampling? Verified: cylinder 0.1, sphere 1.2, brick 6.6,
    # tetrahedron 17.4.
    #
    # And a HIGH QUANTILE rather than a mean, because points close to the rotation
    # axis barely move no matter what the body's symmetry is, so averaging over them
    # dilutes the signal -- with a mean, a brick read 0.47, inside the symmetric
    # range. The 90th percentile asks whether the WORST-displaced part of the surface
    # finds a home, which is what symmetry actually promises.
    within = np.linalg.norm(cloud[:, None] - cloud[None], axis=-1)
    np.fill_diagonal(within, np.inf)
    spacing = max(float(within.min(1).mean()), 1e-9)
    smallest = math.inf
    for degrees in SMALL_TURNS:
        angle = math.radians(degrees)
        column = (math.cos(angle) * np.eye(3) + math.sin(angle) * cross
                  + (1 - math.cos(angle)) * outer)
        turned = cloud @ column.T
        gap = np.linalg.norm(cloud[:, None] - turned[None], axis=-1)
        distance = max(float(np.quantile(gap.min(1), QUANTILE)),
                       float(np.quantile(gap.min(0), QUANTILE))) / spacing
        smallest = min(smallest, float(distance))
    return smallest


class HeadingHead(nn.Module):
    """Bins over the circle, or a (cos, sin) regression, on cached trunk features."""

    def __init__(self, feature_dim: int, bins: int, width: int = 128,
                 mode: str = "bins"):
        super().__init__()
        self.mode = mode
        outputs = bins if mode == "bins" else 2
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def extract(model, pool, device, rest_window: int):
    """Cached per-episode features, phi* targets, poses and symmetry scores."""
    rows = []
    with torch.no_grad():
        for index in range(len(pool)):
            batch = to_device(pool[index], device)
            targets, _ = targets_and_stages(batch)
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            if not bool(valid.any()):
                continue
            output = model(**model_inputs(batch))
            frames = output.rotation.shape[1]
            window = np.zeros(frames, dtype=bool)
            window[max(frames - rest_window, 0):] = True
            rest = np.nonzero(valid.cpu().numpy() & window)[0]
            if not len(rest):
                continue
            hidden = output.physical_hidden[0, max(frames - rest_window, 0):]
            mask = batch["input_mask"][0][None, :, None].to(hidden.dtype)
            feature = ((hidden * mask).sum(1)
                       / mask.sum(1).clamp_min(1)).mean(0)
            truth = targets.rotation[0].cpu().numpy()
            predicted = output.rotation[0].cpu().numpy()
            last = int(rest[-1])
            shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
            cloud = shape[0][batch["input_mask"][0]].cpu().numpy()
            rows.append({
                "uid": batch.get("uid", str(index)),
                "feature": feature.cpu(),
                "phi": best_heading(predicted[last], truth[last]),
                "rest": rest,
                "truth": truth,
                "predicted": predicted,
                "symmetry": symmetry_score(cloud, truth[last]),
            })
            if len(rows) % 200 == 0:
                print(f"      {len(rows)} episodes cached", flush=True)
    return rows


def soft_labels(phi: np.ndarray, bins: int, kappa: float) -> torch.Tensor:
    """von Mises soft targets, so neighbouring bins are not treated as unrelated."""
    centres = np.arange(bins) * 2.0 * math.pi / bins
    weight = np.exp(kappa * np.cos(centres[None] - phi[:, None]))
    return torch.tensor(weight / weight.sum(1, keepdims=True), dtype=torch.float32)


def predict_phi(head, features: torch.Tensor, bins: int) -> np.ndarray:
    with torch.no_grad():
        raw = head(features)
    if head.mode == "bins":
        centres = torch.arange(bins) * 2.0 * math.pi / bins
        index = raw.argmax(-1)
        return centres[index].numpy()
    unit = torch.nn.functional.normalize(raw, dim=-1, eps=1e-8).numpy()
    return np.arctan2(unit[:, 1], unit[:, 0])


def evaluate(rows, phis, mask=None) -> dict:
    """Mean resting rotation error per arm, over the selected episodes."""
    totals = {a: [] for a in ARMS}
    for position, row in enumerate(rows):
        if mask is not None and not mask[position]:
            continue
        for arm in ARMS:
            errors = []
            for frame in row["rest"]:
                rotation = row["predicted"][frame]
                if arm == "oracle":
                    rotation = rotation @ heading_rotation(
                        best_heading(rotation, row["truth"][frame])
                    )
                elif arm in ("bins", "regress", "constant"):
                    rotation = rotation @ heading_rotation(phis[arm][position])
                errors.append(float(rotation_geodesic(
                    torch.tensor(rotation, dtype=torch.float32)[None],
                    torch.tensor(row["truth"][frame], dtype=torch.float32)[None],
                ) * DEG))
            totals[arm].append(float(np.mean(errors)))
    return {a: float(np.mean(v)) if v else float("nan") for a, v in totals.items()}


def assemble(rows, kind: str) -> torch.Tensor:
    """Build the head's input from cached rows, without re-extracting anything."""
    hidden = torch.stack([r["feature"] for r in rows])
    if kind == "hidden":
        return hidden
    pose = torch.stack([
        torch.tensor(r["predicted"][int(r["rest"][-1])].reshape(-1),
                     dtype=hidden.dtype)
        for r in rows
    ])
    return pose if kind == "pose" else torch.cat((hidden, pose), -1)


def train_head(rows, mode, bins, kappa, epochs, batch, lr, seed, weights=None,
               kind="hidden"):
    seed_all(seed)
    features = assemble(rows, kind)
    phi = np.array([r["phi"] for r in rows])
    head = HeadingHead(features.shape[-1], bins, mode=mode)
    optimiser = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    if mode == "bins":
        target = soft_labels(phi, bins, kappa)
    else:
        target = torch.tensor(np.stack((np.cos(phi), np.sin(phi)), -1),
                              dtype=torch.float32)
    weight = (torch.ones(len(rows)) if weights is None
              else torch.tensor(weights, dtype=torch.float32))
    generator = torch.Generator().manual_seed(seed)
    head.train()
    for epoch in range(epochs):
        order = torch.randperm(len(rows), generator=generator)
        for start in range(0, len(rows), batch):
            index = order[start:start + batch]
            raw = head(features[index])
            if mode == "bins":
                loss = -(target[index]
                         * torch.log_softmax(raw, -1)).sum(-1)
            else:
                unit = torch.nn.functional.normalize(raw, dim=-1, eps=1e-8)
                loss = 1.0 - (unit * target[index]).sum(-1)
            loss = (loss * weight[index]).sum() / weight[index].sum().clamp_min(1e-8)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    head.eval()
    return head, features


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rest-window", type=int, default=10)
    parser.add_argument("--bins", type=int, default=36)
    parser.add_argument("--kappa", type=float, default=40.0,
                        help="von Mises sharpness for the soft labels; 40 puts most "
                             "mass on the true bin and its neighbours")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--symmetry-split", choices=("median", "threshold"),
                        default="median",
                        help="median: report the more-resolvable half, needing no "
                             "calibrated cut-off. threshold: use --symmetry-threshold.")
    parser.add_argument("--symmetry-threshold", type=float, default=2.0)
    parser.add_argument("--feature", choices=("hidden", "pose", "both"),
                        default="hidden",
                        help="hidden: the trunk's point-pooled hidden state (pooling "
                             "over points is nearly orientation-blind). pose: the "
                             "model's own predicted resting rotation, flattened. "
                             "both: concatenated.")
    parser.add_argument("--cache", default=None,
                        help="path to save/reuse the extracted features. Extraction "
                             "costs ~50 min (the Kabsch head's SVD falls back to CPU "
                             "on MPS) while training the head takes seconds, so a "
                             "cache makes every later sweep free.")
    parser.add_argument("--symmetry-weighted", action="store_true",
                        help="also weight the training loss by the symmetry score")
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

    cache = Path(args.cache) if args.cache else None
    if cache and cache.exists():
        print(f"  reusing cached features from {cache}", flush=True)
        splits = torch.load(cache, map_location="cpu", weights_only=False)
        for split, rows in splits.items():
            print(f"    {split}: {len(rows)} episodes", flush=True)
    else:
        print("  extracting trunk features (frozen, once) ...", flush=True)
        splits = {}
        for split in ("train", "validation"):
            pool = dataset(args.dataset, manifest, split, families=("rigid",),
                           seed=args.seed)
            splits[split] = extract(model, pool, device, args.rest_window)
            print(f"    {split}: {len(splits[split])} episodes", flush=True)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(splits, cache)
            print(f"    cached to {cache}", flush=True)
    train, validation = splits["train"], splits["validation"]
    if not train or not validation:
        raise SystemExit("no episodes extracted")

    symmetry = np.array([r["symmetry"] for r in validation])
    train_symmetry = np.array([r["symmetry"] for r in train])
    cut = (float(np.median(symmetry)) if args.symmetry_split == "median"
           else args.symmetry_threshold)
    resolvable = symmetry >= cut
    weights = (np.clip(train_symmetry / max(cut, 1e-9), 0, 1)
               if args.symmetry_weighted else None)

    print(f"  training heads on {len(train)} episodes "
          f"({args.epochs} epochs, batch {args.batch}) ...", flush=True)
    heads = {}
    for mode in ("bins", "regress"):
        heads[mode], _ = train_head(
            train, mode, args.bins, args.kappa, args.epochs, args.batch,
            args.lr, args.seed, weights, args.feature,
        )
    features = assemble(validation, args.feature)
    constant = circular_mean(np.array([r["phi"] for r in train]))
    phis = {
        "bins": predict_phi(heads["bins"], features, args.bins),
        "regress": predict_phi(heads["regress"], features, args.bins),
        "constant": np.full(len(validation), constant),
    }

    overall = evaluate(validation, phis)
    subset = evaluate(validation, phis, resolvable)
    truth_phi = np.array([r["phi"] for r in validation])

    def circular_error(predicted):
        gap = np.arctan2(np.sin(predicted - truth_phi),
                         np.cos(predicted - truth_phi))
        return float(np.abs(gap).mean() * DEG)

    heading_errors = {k: circular_error(v) for k, v in phis.items()}

    print(f"\n  {len(validation)} validation episodes, "
          f"{int(resolvable.sum())} heading-resolvable "
          f"(symmetry >= {cut:.2f}, {args.symmetry_split} split)\n")
    print(f"  {'arm':<26} {'error (all)':>12} {'resolvable':>11} {'|phi| error':>12}")
    print(f"  {'-'*26} {'-'*12} {'-'*11} {'-'*12}")
    labels = {"model": "model (baseline)", "oracle": "oracle heading (ceiling)",
              "bins": f"{args.bins}-bin classifier  [NEW]",
              "regress": "(cos, sin) regression",
              "constant": "constant phi (prior)"}
    for arm in ARMS:
        phi_error = (f"{heading_errors[arm]:>11.1f}°"
                     if arm in heading_errors else "           —")
        print(f"  {labels[arm]:<26} {overall[arm]:>11.2f}° "
              f"{subset[arm]:>10.2f}° {phi_error}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e30_heading_head",
        "train_episodes": len(train), "validation_episodes": len(validation),
        "resolvable_episodes": int(resolvable.sum()),
        "bins": args.bins, "kappa": args.kappa, "epochs": args.epochs,
        "feature": args.feature,
        "symmetry_split": args.symmetry_split, "symmetry_cut": cut,
        "symmetry_weighted": bool(args.symmetry_weighted),
        "symmetry_median": float(np.median(symmetry)),
        "constant_phi_degrees": constant * DEG,
        "error_all": overall, "error_resolvable": subset,
        "heading_error_degrees": heading_errors,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    ceiling = overall["model"] - overall["oracle"]
    gain = overall["model"] - overall["bins"]
    over_prior = overall["constant"] - overall["bins"]
    print(f"    oracle heading correction is worth {ceiling:+.2f}° "
          f"(stage A predicted 5-15°)")
    print(f"    the classifier is worth            {gain:+.2f}°")
    print(f"    the classifier over the prior      {over_prior:+.2f}°")
    print(f"    heading angle error: classifier {heading_errors['bins']:.1f}° "
          f"vs prior {heading_errors['constant']:.1f}°")
    if ceiling < 2.0:
        print("\n    HEADING IS NOT WORTH THE ROTATION ERROR stage A implied. Even a")
        print("    perfect heading correction barely moves the geodesic error, so the")
        print("    decomposition overstated heading's share. Stop here.")
    elif gain > 1.0 and over_prior > 1.0:
        print("\n    THE CIRCULAR HEAD LEARNS HEADING. It beats both the uncorrected")
        print("    model and the dataset prior, which is the first head in this project")
        print("    to convert an error decomposition into a real reduction.")
    elif over_prior <= 1.0:
        print("\n    AT THE PRIOR. The head reproduces the dataset's marginal heading")
        print("    and nothing more -- the same failure mode as E16's selector. Heading")
        print("    is conditionally predictable per stage A, but not from these features.")
    else:
        print("\n    Mixed: the head beats the prior but not the uncorrected model by")
        print("    enough to deploy. Report the oracle gap as the remaining headroom.")


if __name__ == "__main__":
    main()
