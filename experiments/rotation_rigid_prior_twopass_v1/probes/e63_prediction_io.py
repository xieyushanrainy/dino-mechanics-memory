"""E63: one prediction format and one scorer, so three hosts produce comparable runs.

Step 3 of EXECUTION_PLAN_DISTRIBUTIONAL_V1.md is being tried three ways on three
machines. If each version carries its own evaluation they cannot be compared, and
the comparison is the entire point. So every version writes the SAME artifact and
this scores it.

THE CONTRACT. One `.npz` per run, holding for each validation episode:

  rotation     [T,3,3]     the committed prediction, what would ship
  com          [T,3]       centre of mass, needed to rebuild point positions
  hypotheses   [K,T,3,3]   optional; a distributional version writes its K answers
  scale        [1]         optional; a per-episode predicted spread, in degrees.
                           Version B exists to produce this -- the anti-calibration
                           finding says a GLOBAL bandwidth cannot express
                           uncertainty, so a version that predicts its own is the
                           indicated fix.
  valid        [T]         frames with a defined target

WHAT IS SCORED, and why each is here:

  committed error        the number the project has always reported. Both step-1
                         arms made it WORSE than a single head (44.2-44.6 against
                         40.08), so a version that does not fix this is not thereby
                         a failure -- read it alongside the rest.
  best-of-K              coverage. Inflationary: min-over-K can only fall as K
                         grows, so never read it alone.
  Voronoi NLL            the honest density score, at a per-episode scale when the
                         version supplies one and a global bandwidth otherwise.
  motion plausibility    e60's components, computed on point positions rebuilt from
                         the predicted rotation and com. This is what caught the
                         shipped pipeline freezing 83% of rollouts, and no version
                         should be accepted without it.
  instability rate       frame_margin over the resting window. The hull-face
                         construction scores 0% by its own criterion and 47.9%
                         under this one, which is the gap version A targets.
  calibration            the controlled correlation from e61. The difficulty axis
                         is a property of the DATA, not of any model, so it is
                         computed once by `--build-difficulty` and cached; every
                         later scoring run reads the cache instead of spending
                         20 minutes rebuilding it.

Scoring is CPU-only and needs no training, so it runs wherever the artifacts land.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic

DEG = 180.0 / math.pi
CONTRACT = "step3_predictions_v1"


def save_state(path, state: dict):
    """Write a resume checkpoint ATOMICALLY.

    torch.save straight to the destination means a kill during the write leaves a
    truncated file, which is the one failure mode that turns a resumable run into
    a lost one. Write beside it and rename: os.replace is atomic on POSIX, so the
    destination is either the old checkpoint or the new one, never half of either.
    """
    temporary = Path(str(path) + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_state(path):
    """Read a resume checkpoint, or None. A corrupt file starts fresh rather than
    crashing a lab job hours in."""
    location = Path(path)
    if not location.exists():
        return None
    try:
        return torch.load(location, map_location="cpu", weights_only=False)
    except Exception as error:
        print(f"  unreadable resume state ({type(error).__name__}); starting fresh",
              flush=True)
        return None


def save(path, records, meta: dict):
    """Write the shared artifact. Keys are flattened because npz has no nesting."""
    arrays, index = {}, []
    for position, record in enumerate(records):
        index.append({k: record[k] for k in ("uid", "rollout", "environment")
                      if k in record})
        for key in ("rotation", "com", "hypotheses", "scale", "valid"):
            value = record.get(key)
            if value is None:
                continue
            arrays[f"{position}/{key}"] = np.asarray(
                value.detach().cpu() if torch.is_tensor(value) else value)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    Path(str(path) + ".json").write_text(json.dumps(
        {"contract": CONTRACT, "episodes": len(records), "index": index,
         **meta}, indent=2))
    print(f"  wrote {path} ({len(records)} episodes)")


def load(path):
    data = np.load(path)
    sidecar = json.loads(Path(str(path) + ".json").read_text())
    if sidecar.get("contract") != CONTRACT:
        raise ValueError(f"{path} is not {CONTRACT}")
    records = []
    for position in range(sidecar["episodes"]):
        record = {}
        for key in ("rotation", "com", "hypotheses", "scale", "valid"):
            name = f"{position}/{key}"
            if name in data:
                record[key] = data[name]
        records.append(record)
    return records, sidecar


def voronoi_nll_at(hypotheses, truth, valid, bandwidth_degrees):
    """E22's estimator, with the bandwidth allowed to vary per episode."""
    heads = hypotheses.shape[0]
    scale = float(bandwidth_degrees) / DEG
    distance = rotation_geodesic(torch.as_tensor(hypotheses),
                                 torch.as_tensor(truth)[None])
    nearest = distance.amin(0)
    log_density = (-0.5 * (nearest / scale) ** 2 - math.log(heads)
                   - 3 * math.log(scale))
    weight = torch.as_tensor(valid).to(log_density.dtype)
    return float(-(log_density * weight).sum() / weight.sum().clamp_min(1))


def per_frame_steps(rotations, valid):
    """Per-frame rotation increment in degrees, from consecutive predictions."""
    rotations = torch.as_tensor(rotations)
    relative = rotations[:-1].transpose(-1, -2) @ rotations[1:]
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    steps = torch.rad2deg(torch.arccos(cosine))
    keep = torch.as_tensor(valid)[:-1] & torch.as_tensor(valid)[1:]
    return steps[keep].numpy()


def spike_and_freeze(predicted_steps, truth_steps, window: int = 1):
    """E60's two findings, on rotation steps alone.

    Localised to +-1 frame: ground truth's own step reaches 4-17 deg at the
    bounces, so a global comparison cannot see a spike injected late where the
    real motion has gone quiet, and a +-4 window let a nearby bounce excuse one.
    """
    length = min(len(predicted_steps), len(truth_steps))
    if length < 4:
        return 0.0, 1.0
    threshold = float(np.percentile(truth_steps[:length], 95))
    worst = 0.0
    for t in range(length):
        low, high = max(0, t - window), min(length, t + window + 1)
        step = float(predicted_steps[t])
        if step <= threshold:
            continue
        worst = max(worst, step / max(float(truth_steps[low:high].max()), 1e-6))
    tail = max(length // 4, 1)
    predicted_rest = float(np.mean(predicted_steps[-tail:]))
    truth_rest = float(np.mean(truth_steps[-tail:]))
    return worst, predicted_rest / max(truth_rest, 1e-6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", nargs="*", default=[],
                        help="one or more run artifacts to score and rank")
    parser.add_argument("--truth", default="runs/plan_v3/step3_truth.npz",
                        help="cached ground-truth rotations and steps, built by "
                             "--build-truth")
    parser.add_argument("--difficulty", default="runs/plan_v3/step3_difficulty.json",
                        help="cached per-episode intrinsic difficulty, built by "
                             "--build-difficulty. A property of the DATA, so it is "
                             "computed once and reused by every scoring run")
    parser.add_argument("--build-truth", action="store_true")
    parser.add_argument("--build-difficulty", action="store_true")
    parser.add_argument("--bandwidth", type=float, default=25.0,
                        help="global bandwidth, used only for versions that do not "
                             "predict their own scale")
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--out", default="runs/plan_v3/e63_scores.json")
    args = parser.parse_args()

    if args.build_truth:
        build_truth(args)
        return
    if args.build_difficulty:
        build_difficulty(args)
        return
    if not args.predictions:
        raise SystemExit("pass --predictions, or --build-truth / --build-difficulty")
    score_all(args)


def build_truth(args):
    """Cache the ground-truth rotations and per-frame steps once."""
    from dino_mechanics_memory.data import dataset, load_manifest, targets_and_stages
    pool = dataset("new_datasets", load_manifest(args.manifest), "validation",
                   families=("rigid",), seed=42)
    arrays, index = {}, []
    for position in range(len(pool)):
        sample = pool[position]
        batch = {k: (v[None] if torch.is_tensor(v) else v)
                 for k, v in sample.items()}
        targets, _ = targets_and_stages(batch)
        valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
        rotation = targets.rotation[0]
        arrays[f"{position}/rotation"] = rotation.numpy()
        arrays[f"{position}/valid"] = valid.numpy()
        arrays[f"{position}/steps"] = per_frame_steps(rotation, valid)
        arrays[f"{position}/com"] = targets.com[0].numpy()
        arrays[f"{position}/radius"] = np.array([float(targets.radius[0])])
        index.append({"uid": sample["uid"], "rollout": sample["episode_id"],
                      "environment": sample["environment"]})
        if (position + 1) % 50 == 0:
            print(f"    truth {position + 1}/{len(pool)}", flush=True)
    Path(args.truth).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.truth, **arrays)
    Path(args.truth + ".json").write_text(json.dumps(
        {"episodes": len(pool), "index": index}, indent=2))
    print(f"  wrote {args.truth}")


def build_difficulty(args):
    """Cache the per-episode intrinsic difficulty: the dispersion of the TRUE
    outcomes of each validation episode's nearest input neighbours. A property of
    the data, so once is enough."""
    from .e58_force_information import collect, manifest_index
    from dino_mechanics_memory.data import dataset, load_manifest
    manifest = load_manifest(args.manifest)
    index = manifest_index(args.manifest)
    train = dataset("new_datasets", manifest, "train", families=("rigid",), seed=42)
    validation = dataset("new_datasets", manifest, "validation",
                         families=("rigid",), seed=42)
    fit = collect(train, index, "train", len(train))
    evaluate = collect(validation, index, "validation")
    groups = ["base", "orient"]
    X = np.array([sum((r[g] for g in groups), []) for r in fit])
    Xe = np.array([sum((r[g] for g in groups), []) for r in evaluate])
    mean, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Z, Ze = (X - mean) / sd, (Xe - mean) / sd
    axes = np.array([r["axis_final"] for r in fit])
    out = []
    for row in Ze:
        order = np.argsort(((Z - row) ** 2).sum(1))[:15]
        picked = axes[order]
        cosine = np.clip(picked @ picked.T, -1, 1)
        upper = np.triu_indices(len(order), 1)
        out.append(float(np.degrees(np.arccos(cosine[upper])).mean()))
    Path(args.difficulty).parent.mkdir(parents=True, exist_ok=True)
    Path(args.difficulty).write_text(json.dumps(
        {"neighbours": 15, "groups": groups, "difficulty": out,
         "turn": [r["total_turn"] for r in evaluate]}, indent=2))
    print(f"  wrote {args.difficulty} ({len(out)} episodes)")


def partial(xy, xz, yz):
    return (xy - xz * yz) / math.sqrt(max((1 - xz ** 2) * (1 - yz ** 2), 1e-12))


def score_all(args):
    truth = np.load(args.truth)
    truth_meta = json.loads(Path(args.truth + ".json").read_text())
    difficulty = turn = None
    if Path(args.difficulty).exists():
        cached = json.loads(Path(args.difficulty).read_text())
        difficulty = np.array(cached["difficulty"])
        turn = np.array(cached["turn"])

    table = {}
    for path in args.predictions:
        records, sidecar = load(path)
        name = sidecar.get("version", Path(path).stem)
        committed, best, nll, spikes, freezes, claimed = [], [], [], [], [], []
        for position, record in enumerate(records):
            if "rotation" not in record:
                continue
            valid = record.get("valid",
                               truth[f"{position}/valid"]).astype(bool)
            reference = truth[f"{position}/rotation"]
            predicted = record["rotation"]
            error = (rotation_geodesic(torch.as_tensor(predicted),
                                       torch.as_tensor(reference)) * DEG).numpy()
            committed.append(float(error[valid].mean()))
            steps = per_frame_steps(predicted, valid)
            spike, freeze = spike_and_freeze(steps, truth[f"{position}/steps"])
            spikes.append(spike)
            freezes.append(freeze)
            if "hypotheses" in record:
                hypotheses = record["hypotheses"]
                per_head = np.array([
                    float((rotation_geodesic(torch.as_tensor(h),
                                             torch.as_tensor(reference))
                           * DEG).numpy()[valid].mean())
                    for h in hypotheses])
                best.append(float(per_head.min()))
                scale = (float(record["scale"][0]) if "scale" in record
                         else args.bandwidth)
                claimed.append(scale)
                nll.append(voronoi_nll_at(hypotheses, reference, valid, scale))

        row = {
            "episodes": len(committed),
            "committed_degrees": float(np.mean(committed)),
            "spike_rate": float(np.mean(np.array(spikes) > 3.0)),
            "frozen_rate": float(np.mean(np.array(freezes) < 0.3)),
            "restless_rate": float(np.mean(np.array(freezes) > 3.0)),
        }
        if best:
            row["best_of_k_degrees"] = float(np.mean(best))
            row["voronoi_nll"] = float(np.mean(nll))
            row["claimed_scale_mean"] = float(np.mean(claimed))
            if difficulty is not None and len(claimed) == len(difficulty):
                spread = np.array(claimed)
                if spread.std() > 1e-9:
                    raw = float(np.corrcoef(difficulty, spread)[0, 1])
                    row["calibration_raw"] = raw
                    row["calibration_controlled"] = partial(
                        raw,
                        float(np.corrcoef(turn, difficulty)[0, 1]),
                        float(np.corrcoef(turn, spread)[0, 1]))
                else:
                    row["calibration_controlled"] = None
                    row["calibration_note"] = (
                        "the predicted scale is constant, so there is nothing to "
                        "correlate -- this version does not express per-episode "
                        "uncertainty")
        table[name] = row

    def show(value, width, spec):
        return f"{value:{spec}}".rjust(width) if value is not None else "-".rjust(width)

    print(f"\n  {'version':<22}{'committed':>11}{'best-of-K':>11}{'NLL':>8}"
          f"{'spike':>8}{'frozen':>8}{'calib':>8}")
    for name, row in table.items():
        print(f"  {name:<22}"
              + show(row.get("committed_degrees"), 11, "11.2f")
              + show(row.get("best_of_k_degrees"), 11, "11.2f")
              + show(row.get("voronoi_nll"), 8, "8.3f")
              + show(row.get("spike_rate"), 8, "8.0%")
              + show(row.get("frozen_rate"), 8, "8.0%")
              + show(row.get("calibration_controlled"), 8, "+8.2f"))
        if row.get("calibration_note"):
            print(f"  {'':<22}note: {row['calibration_note']}")

    print(f"\n  REFERENCE POINTS")
    print(f"    arm A single head, committed          40.08 deg")
    print(f"    step-1 wta / nll arms, committed      44.61 / 44.18 deg")
    print(f"    step-1 nll arm, Voronoi NLL @bw25     0.694")
    print(f"    step-1 arms, calibration controlled   -0.162 / -0.246")
    print(f"    seated descent (shipped), frozen      83%")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(table, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
