"""E61: does the mixture know WHEN it does not know? The calibration check.

Step 2 of EXECUTION_PLAN_DISTRIBUTIONAL_V1.md, and the only test that separates two
very different things a wide output could mean:

  learned the distribution   the claimed spread is LARGE where the outcome is
                             genuinely uncertain and SMALL where it is determined
  emitted a wide spread      the claimed spread is the same everywhere, and
                             best-of-K flattered it for hedging

E57 established that the outcome is only partly determined by the input -- episodes
with near-identical starting conditions end up 33.6 deg apart. A calibrated model
should reproduce that: wide where its input neighbourhood disagrees, narrow where it
agrees.

THE TEST IS DELIBERATELY UNIT-FREE. Matching absolute numbers would be a trap: the
K hypotheses are a QUANTISER, trained to spread out and cover, while two real
outcomes are SAMPLES. A quantiser that covers a distribution well has larger
pairwise distances than two random draws from it, so "model spread == pair distance"
is the wrong equality even for a perfectly calibrated model. What is comparable is
whether the two move TOGETHER:

  per validation episode
    claimed spread      mean pairwise geodesic between the model's K hypotheses
    intrinsic difficulty  dispersion of the TRUE outcomes of its k nearest
                          neighbours in input space -- what the data says is
                          knowable from an input like this one

  correlation > 0, and rising across difficulty quartiles   calibrated
  correlation ~ 0, flat across quartiles                    uniform hedging

A ratio is reported too, but as context rather than as the verdict -- and after
running this, do not read the ratio at all. The difficulty axis is only as good as
the neighbourhood: even over the complete 4137-episode train pool in 22 standardised
dimensions, the 15 nearest neighbours' outcomes disperse by 65-92 deg, against the
33.6 deg that e57 measured for GENUINELY close pairs. So the absolute level is
inflated by an unknown factor and the ratio inherits that. What survives is the
ORDERING -- episodes whose neighbours disagree more really are harder -- which is
all the correlation needs.

CAVEAT ON THE CHECKPOINT. The only trained K=5 mixture on disk is from the v2 era
and saw 200 training episodes (step 4992, head spread 41.09 deg, best-of-5 35.62).
Its heads did genuinely separate, so the test is meaningful, but a model this
undertrained may be miscalibrated purely from undertraining. Read the SHAPE of the
result (does spread track difficulty) rather than its absolute level, and re-run on
whatever step 1 produces.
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
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .e58_force_information import collect, manifest_index

DEG = 180.0 / math.pi


def pairwise_mean(rotations: torch.Tensor) -> float:
    """Mean pairwise geodesic, degrees, over a set of rotations [N,3,3]."""
    count = rotations.shape[0]
    if count < 2:
        return 0.0
    distance = rotation_geodesic(rotations[:, None], rotations[None, :]) * DEG
    index = torch.triu_indices(count, count, offset=1)
    return float(distance[index[0], index[1]].mean())


def partial(xy: float, xz: float, yz: float) -> float:
    """Correlation of x and y with z held fixed.

    Needed because TURN MAGNITUDE is a plausible common cause of both axes here,
    which would manufacture a spurious anti-correlation. A small-turn episode has
    an ill-conditioned rotation axis, so its neighbours' axes disperse widely and
    its measured "difficulty" is inflated by noise; the same episode's hypotheses
    all sit near the identity, so their pairwise geodesic -- the "claimed spread"
    -- is small. High difficulty with low claimed spread, from nothing but a small
    rotation. This removes that path before the correlation is read.
    """
    denominator = math.sqrt(max((1 - xz ** 2) * (1 - yz ** 2), 1e-12))
    return (xy - xz * yz) / denominator


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(x):
        order = np.argsort(np.argsort(x))
        return order.astype(float)
    ra, rb = rank(a), rank(b)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--checkpoint",
                        default="runs/e15_mixture_head_v1/checkpoints/resume_K5_N200.pt")
    parser.add_argument("--heads", type=int, default=5)
    parser.add_argument("--neighbours", type=int, default=15,
                        help="k nearest train episodes used to estimate what is "
                             "knowable from an input like this one")
    parser.add_argument("--fit-episodes", type=int, default=0,
                        help="0 = the complete train split. The neighbourhood is "
                             "only as good as the pool: at 60 episodes the "
                             "'nearest 8' sit at 72-96 deg of outcome dispersion, "
                             "which is e57's ~90 deg UNRELATED baseline -- i.e. no "
                             "resolution at all. Use the full pool.")
    parser.add_argument("--groups", default="base,orient",
                        help="feature groups defining input similarity. base+orient "
                             "is what a model could know at inference; force and "
                             "material are metadata and would tighten the "
                             "neighbourhood unfairly")
    parser.add_argument("--out", default="runs/plan_v3/e61_calibration.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    manifest = load_manifest(args.manifest)
    index = manifest_index(args.manifest)
    groups = [g for g in args.groups.split(",") if g]

    train_pool = dataset("new_datasets", manifest, "train", families=("rigid",), seed=42)
    validation_pool = dataset("new_datasets", manifest, "validation",
                              families=("rigid",), seed=42)
    print(f"  {len(train_pool)} train, {len(validation_pool)} validation", flush=True)

    # --- what the DATA says is knowable, per validation episode ---
    fit = collect(train_pool, index, "train",
                  min(args.fit_episodes, len(train_pool)) if args.fit_episodes
                  else len(train_pool))
    evaluate = collect(validation_pool, index, "validation")
    X = np.array([sum((r[g] for g in groups), []) for r in fit])
    Xe = np.array([sum((r[g] for g in groups), []) for r in evaluate])
    mean, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Z, Ze = (X - mean) / sd, (Xe - mean) / sd
    train_axes = torch.tensor(np.array([r["axis_final"] for r in fit]))
    train_turns = np.array([r["total_turn"] for r in fit])

    difficulty, neighbour_turn_sd = [], []
    for row in Ze:
        order = np.argsort(((Z - row) ** 2).sum(1))[:args.neighbours]
        # dispersion of the neighbours' true outcomes: the angle between their
        # final rotation AXES, plus the spread of their turn magnitudes
        axes = train_axes[order]
        cosine = (axes[:, None, :] * axes[None, :, :]).sum(-1).clamp(-1, 1)
        upper = torch.triu_indices(len(order), len(order), offset=1)
        difficulty.append(float(torch.rad2deg(torch.arccos(
            cosine[upper[0], upper[1]])).mean()))
        neighbour_turn_sd.append(float(train_turns[order].std()))
    difficulty = np.array(difficulty)
    neighbour_turn_sd = np.array(neighbour_turn_sd)

    # --- what the MODEL claims, per validation episode ---
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    seed_all(42)
    model = build(config, device, args.heads, config.model.blocks, "kabsch")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    print(f"  mixture: K={state.get('heads')} step={state.get('step')}", flush=True)

    claimed, best_of_k = [], []
    for position in range(len(evaluate)):
        batch = to_device(validation_pool[position], device)
        targets, _ = targets_and_stages(batch)
        valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
        if int(valid.sum()) < 4:
            claimed.append(np.nan); best_of_k.append(np.nan); continue
        with torch.no_grad():
            model(**model_inputs(batch))
            stack = model.final_kabsch.stack        # [B, K, T, 3, 3]
        final = int(valid.nonzero()[-1])
        hypotheses = stack[0, :, final]
        claimed.append(pairwise_mean(hypotheses))
        truth = targets.rotation[0, final]
        best_of_k.append(float((rotation_geodesic(
            hypotheses, truth[None]) * DEG).min()))
        if (position + 1) % 50 == 0:
            print(f"    model {position + 1}/{len(evaluate)}", flush=True)

    claimed = np.array(claimed)
    best_of_k = np.array(best_of_k)
    keep = ~np.isnan(claimed)
    claimed, best_of_k = claimed[keep], best_of_k[keep]
    difficulty, neighbour_turn_sd = difficulty[keep], neighbour_turn_sd[keep]
    print(f"\n  {int(keep.sum())} validation episodes scored\n")

    pearson = float(np.corrcoef(difficulty, claimed)[0, 1])
    rho = spearman(difficulty, claimed)
    print(f"  DOES THE CLAIMED SPREAD TRACK WHAT IS ACTUALLY KNOWABLE?")
    print(f"    Pearson  {pearson:+.3f}")
    print(f"    Spearman {rho:+.3f}")

    # the confound check: turn magnitude as a common cause of both axes
    turn = np.array([r["total_turn"] for r in evaluate])[keep]
    turn_difficulty = float(np.corrcoef(turn, difficulty)[0, 1])
    turn_claimed = float(np.corrcoef(turn, claimed)[0, 1])
    controlled = partial(pearson, turn_difficulty, turn_claimed)
    print(f"\n  CONFOUND CHECK -- turn magnitude as a common cause")
    print(f"    turn vs difficulty      {turn_difficulty:+.3f}")
    print(f"    turn vs claimed spread  {turn_claimed:+.3f}")
    print(f"    difficulty vs claimed, TURN HELD FIXED   {controlled:+.3f}")
    if abs(pearson) > 0.05 and abs(controlled) < abs(pearson) * 0.5:
        print(f"    -> most of the raw correlation runs THROUGH turn magnitude; "
              f"read the\n       controlled number, not the raw one")

    print(f"\n  by intrinsic-difficulty quartile ({args.neighbours} nearest "
          f"neighbours, features: {args.groups})")
    print(f"  {'quartile':<12}{'n':>5}{'difficulty':>12}{'claimed':>10}"
          f"{'ratio':>8}{'best-of-K':>11}")
    edges = np.quantile(difficulty, [0.25, 0.5, 0.75])
    bucket = np.digitize(difficulty, edges)
    rows = []
    for b in range(4):
        pick = bucket == b
        if not pick.any():
            continue
        d, c = difficulty[pick].mean(), claimed[pick].mean()
        rows.append({"quartile": b + 1, "n": int(pick.sum()),
                     "difficulty": float(d), "claimed": float(c),
                     "ratio": float(c / max(d, 1e-6)),
                     "best_of_k": float(best_of_k[pick].mean())})
        print(f"  {f'Q{b + 1}':<12}{int(pick.sum()):>5}{d:12.1f}{c:10.1f}"
              f"{c / max(d, 1e-6):8.2f}{best_of_k[pick].mean():11.1f}")

    ratio = float(claimed.mean() / max(difficulty.mean(), 1e-6))
    print(f"\n  overall: claimed {claimed.mean():.1f} deg against intrinsic "
          f"{difficulty.mean():.1f} deg, ratio {ratio:.2f}")
    print(f"  (a quantiser covering a distribution has LARGER pairwise distances")
    print(f"   than two samples from it, so a calibrated model sits above 1.0 here;")
    print(f"   the ratio is context, the correlation is the verdict)")

    # the verdict reads the CONTROLLED correlation, since the raw one has a
    # known confound path through turn magnitude
    verdict = (
        f"CONFOUNDED -- raw {pearson:+.2f} but {controlled:+.2f} with turn "
        f"magnitude held fixed, so most of the raw signal is the small-turn "
        f"artefact rather than calibration either way"
        if abs(pearson) > 0.05 and abs(controlled) < abs(pearson) * 0.5 else
        f"CALIBRATED IN SHAPE -- the claimed spread tracks what is knowable "
        f"(Spearman {rho:+.2f}, controlled {controlled:+.2f}); the model is "
        f"estimating uncertainty, not hedging"
        if rho >= 0.25 and controlled >= 0.15 else
        f"ANTI-CALIBRATED -- controlled {controlled:+.2f}: the claimed spread is "
        f"NARROWER where the outcome is less knowable, which is worse than flat"
        if controlled <= -0.15 else
        f"WEAK -- Spearman {rho:+.2f}; some signal, but the claimed spread barely "
        f"tracks difficulty" if rho >= 0.1 else
        f"UNIFORM HEDGING -- Spearman {rho:+.2f}, controlled {controlled:+.2f}. The "
        f"claimed spread does not track what is knowable, so best-of-K was "
        f"rewarding width rather than knowledge. NOTE: NLL training is NOT the fix "
        f"-- measured on both arms, it made this WORSE (-0.25 against -0.16), "
        f"because the Voronoi bandwidth is a global constant and nothing in the "
        f"loss rewards being narrow per episode. A model that PREDICTS its own "
        f"scale is what this needs.")
    print(f"\n  VERDICT: {verdict}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "checkpoint": args.checkpoint, "heads": args.heads,
        "neighbours": args.neighbours, "groups": groups,
        "episodes": int(keep.sum()),
        "pearson": pearson, "spearman": rho, "ratio": ratio,
        "turn_vs_difficulty": turn_difficulty, "turn_vs_claimed": turn_claimed,
        "controlled_for_turn": controlled,
        "claimed_mean": float(claimed.mean()),
        "difficulty_mean": float(difficulty.mean()),
        "best_of_k_mean": float(best_of_k.mean()),
        "quartiles": rows, "verdict": verdict,
    }, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
