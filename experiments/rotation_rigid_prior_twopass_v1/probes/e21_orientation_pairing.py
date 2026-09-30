#!/usr/bin/env python3
"""E21: is E8's 18.6 deg "irreducible spread" real, or an artefact of the pairing?

WHY THIS NEEDS CHECKING
E8 is the foundation of the whole diagnosis: it pairs episodes whose OBSERVATION
DESCRIPTORS are close and reports the outcome divergence that survives as the
descriptors converge -- 18.6 deg -- as the irreducible uncertainty no point
predictor can beat.

That descriptor is seven numbers: COM velocity (3), spin axis x rate (3), floor
gap (1). It contains NO ORIENTATION. So two drops of the same object, at the same
speed, same spin rate, same height, one landing corner-first and one face-first,
are scored as "near-identical observations". They then diverge enormously -- and
E8 counts that as irreducible physics.

PhysiFormer (arXiv 2606.27364) conditions on full vertex positions, so orientation
is implicit for them and their multimodality genuinely comes from unobserved
physics (friction, restitution). Reading their setup is what exposed this gap in
ours.

Note the asymmetry that makes this worth testing rather than assuming: OUR MODEL
sees the whole point cloud, so it has orientation. Only the ANALYSIS descriptor
lacks it. So an inflated E8 intercept would mean we credited the data with
uncertainty that is really the descriptor failing to tell two situations apart --
and the model would have more headroom than we claimed.

WHAT THIS MEASURES
Orientation difference is a PAIRWISE quantity, not a per-episode channel: within a
uid the point ordering is shared, so the Kabsch angle between two episodes'
observed frames x1 IS their relative orientation. Two readings:

  (a) stratified -- WITHIN each descriptor-distance bin, split by orientation
      angle. Holding kinematics fixed isolates what orientation alone explains,
      which is the only way to tell a confound from a coincidence.
  (b) partial correlation -- orientation difference against divergence, within
      bins, so descriptor distance cannot drive it.

A first version instead folded orientation into the pair distance and compared
intercepts. That was INVALID and is recorded here as a trap: orientation
differences between rollouts of one object average ~38 deg, so every pair moves
into the far bins and the "closest populated bin" is no longer close. It compared
a 0.5-1.0 bin against a 2.0-4.0 bin and read the difference as a result.

READING IT
  intercept drops a lot -> E8 overstated the irreducible spread. The target is
      more predictable than claimed and the model has more headroom. E15/E17 are
      unaffected (best-of-K vs its jitter null is measured directly), but E8, E16,
      E19 and E20 all use this descriptor and would need restating.
  intercept holds       -> the diagnosis survives a strictly stronger pairing and
      gets stronger. 18.6 deg is not a descriptor artefact.

Ground truth only; no model is loaded. Sealed test is never touched.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.data import dataset, load_manifest, targets_and_stages
from dino_mechanics_memory.model import centered_reference

from ..model import _masked_step_rotation
from .e19_spread_calibration import correlate
from .e8_outcome_divergence import DISTANCE_BINS, describe

DEG = 180.0 / torch.pi
# Orientation strata, in degrees of relative rotation between the two observed
# frames. The first bucket is "genuinely the same pose".
ORIENTATION_BINS = (0.0, 10.0, 30.0, 60.0, 120.0, 180.1)


def relative_orientation(a: dict, b: dict) -> float:
    """Kabsch angle between two episodes' observed frames, in degrees.

    Valid only within a uid, where the point ordering is shared -- which is
    exactly where E8 forms its pairs.
    """
    mask = a["mask"] & b["mask"]
    if int(mask.sum()) < 3:
        return float("nan")
    rotation = _masked_step_rotation(a["x1"][None], b["x1"][None], mask[None])
    identity = torch.eye(3, dtype=rotation.dtype).expand_as(rotation)
    return float(rotation_geodesic(identity, rotation)[0]) * DEG


def label_for(value: float, edges) -> str:
    return next(
        f"{low}-{high}" for low, high in zip(edges, edges[1:])
        if low <= value < high
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--split", default="both",
                        choices=("validation", "train", "both"))
    parser.add_argument("--device", default="mps",
                        help="only used for the Kabsch SVDs; cpu is fine too")
    parser.add_argument("--near", type=float, default=0.5,
                        help="descriptor distance E8 already calls near-identical")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    splits = ("train", "validation") if args.split == "both" else (args.split,)
    records = []
    for split in splits:
        pool = dataset(args.dataset, manifest, split, families=("rigid",), seed=42)
        print(f"  loading {split} ({len(pool)} episodes)", flush=True)
        for index in range(len(pool)):
            sample = pool[index]
            record = describe(sample)
            # describe() keeps only the descriptor; the pairwise Kabsch needs the
            # observed cloud itself.
            record["x1"] = sample["x1"]
            record["mask"] = sample["input_mask"].bool()
            record["split"] = split
            records.append(record)
            if len(records) % 400 == 0:
                print(f"    described {len(records)}", flush=True)

    stacked = torch.stack([r["descriptor"] for r in records])
    scale = stacked.std(0).clamp_min(1e-6)
    for record in records:
        record["descriptor"] = record["descriptor"] / scale

    groups = defaultdict(list)
    for record in records:
        groups[(record["uid"], record["environment"], record["split"])].append(record)

    pairs = []
    for group in groups.values():
        for a, b in combinations(group, 2):
            valid = a["valid"] & b["valid"]
            if not bool(valid.any()):
                continue
            angle = relative_orientation(a, b)
            if angle != angle:          # NaN
                continue
            pairs.append({
                "descriptor_distance": float(
                    torch.linalg.vector_norm(a["descriptor"] - b["descriptor"])
                ),
                "orientation_degrees": angle,
                "divergence": float(
                    (rotation_geodesic(a["rotation"], b["rotation"]) * DEG)[valid].mean()
                ),
            })
    print(f"\n  {len(pairs)} within-uid pairs\n", flush=True)
    if len(pairs) < 50:
        raise SystemExit("too few pairs")

    # (a) Within each descriptor bin, does orientation predict divergence?
    #     Holding kinematics fixed is what separates a confound from a
    #     coincidence: unconditioned, orientation and kinematics covary.
    by_bin = defaultdict(list)
    for p in pairs:
        by_bin[label_for(p["descriptor_distance"], DISTANCE_BINS)].append(p)

    print("  (a) orientation within each descriptor-distance bin\n")
    header = "  ".join(
        f"{f'{lo}-{hi}':>11}" for lo, hi in
        zip(ORIENTATION_BINS, ORIENTATION_BINS[1:])
    )
    print(f"      {'descriptor':>12} {'pairs':>6}   {header}")
    print(f"      {'-'*12} {'-'*6}   " + "  ".join(["-"*11] * (len(ORIENTATION_BINS)-1)))
    stratified = {}
    for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
        bin_label = f"{lo}-{hi}"
        group = by_bin.get(bin_label, [])
        if len(group) < 10:
            continue
        cells, row = {}, []
        for olo, ohi in zip(ORIENTATION_BINS, ORIENTATION_BINS[1:]):
            values = [
                p["divergence"] for p in group
                if olo <= p["orientation_degrees"] < ohi
            ]
            if values:
                mean = sum(values) / len(values)
                cells[f"{olo}-{ohi}"] = {"pairs": len(values), "divergence": mean}
                row.append(f"{mean:>7.1f}°({len(values):>2})")
            else:
                row.append(f"{'-':>11}")
        stratified[bin_label] = cells
        print(f"      {bin_label:>12} {len(group):>6}   " + "  ".join(row))
    print("\n      cell = mean outcome divergence (pair count)")

    # (b) Partial correlation: pooled within bins, so descriptor distance is held
    #     fixed by construction and cannot drive the result.
    residuals_x, residuals_y = [], []
    for bin_label, group in by_bin.items():
        if len(group) < 10:
            continue
        mean_o = sum(p["orientation_degrees"] for p in group) / len(group)
        mean_d = sum(p["divergence"] for p in group) / len(group)
        for p in group:
            residuals_x.append(p["orientation_degrees"] - mean_o)
            residuals_y.append(p["divergence"] - mean_d)
    partial = correlate(residuals_x, residuals_y)
    plain = correlate(
        [p["orientation_degrees"] for p in pairs],
        [p["divergence"] for p in pairs],
    )
    print(f"\n  (b) orientation vs divergence")
    print(f"      raw correlation                       {plain:+.3f}")
    print(f"      partial, descriptor distance held fixed {partial:+.3f}")

    # E8's own binning, recomputed on the same pairs, so the two are comparable.
    original = defaultdict(list)
    for p in pairs:
        original[label_for(p["descriptor_distance"], DISTANCE_BINS)].append(
            p["divergence"]
        )
    original_report = {
        label: {"pairs": len(v), "divergence": sum(v) / len(v)}
        for label, v in original.items()
    }

    def intercept(report):
        for low, high in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
            entry = report.get(f"{low}-{high}")
            if entry and entry["pairs"] >= 20:
                return entry["divergence"], f"{low}-{high}", entry["pairs"]
        return float("nan"), "none", 0

    old, old_label, old_pairs = intercept(original_report)
    # How much orientation coverage does the dataset even have? If rollouts of one
    # object never start in similar poses, no pairing can control for orientation
    # and that is itself the finding.
    aligned_pairs = sum(1 for p in pairs if p["orientation_degrees"] < 10.0)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "probe": "e21_orientation_pairing",
        "question": "is E8's irreducible spread inflated by a descriptor with no "
                    "orientation?",
        "split": args.split,
        "pairs": len(pairs),
        "near_threshold": args.near,
        "stratified_by_orientation": stratified,
        "descriptor_only_bins": original_report,
        "descriptor_only_intercept": old,
        "orientation_divergence_correlation": plain,
        "orientation_divergence_partial_correlation": partial,
        "pairs_within_10_degrees": aligned_pairs,
        "sealed_test_used": False,
    }, indent=2) + "\n")

    print(f"\n  E8 intercept (descriptor only): {old:.1f}° "
          f"({old_label}, {old_pairs} pairs)")
    print(f"  pairs starting within 10° of the same pose: "
          f"{aligned_pairs} of {len(pairs)}")
    print(f"\n  wrote {args.output}")

    print("\n  VERDICT")
    if aligned_pairs < 10:
        print(f"    COVERAGE LIMIT. Only {aligned_pairs} of {len(pairs)} within-uid")
        print("    pairs start within 10° of the same pose, so the dataset cannot")
        print("    answer this by matched pairing at all -- every rollout of an")
        print("    object is launched from a different orientation. The partial")
        print("    correlation below is the available evidence.")
    if partial != partial:
        print("    Partial correlation not computable.")
    elif abs(partial) >= 0.3:
        print(f"    Orientation is a CONFOUND (partial {partial:+.3f}): with")
        print("    kinematics held fixed, initial pose still predicts how far")
        print("    outcomes diverge. E8's intercept therefore mixes physical")
        print("    stochasticity with pose differences the descriptor cannot see,")
        print("    and 18.6° is an UPPER BOUND on irreducible spread, not an")
        print("    estimate. E8/E16/E19/E20 need restating; E15/E17 are unaffected")
        print("    (measured directly against a jitter null).")
    elif abs(partial) >= 0.15:
        print(f"    Weak confound (partial {partial:+.3f}). Worth a caveat in the")
        print("    write-up; does not overturn the diagnosis.")
    else:
        print(f"    NOT a confound (partial {partial:+.3f}): with kinematics held")
        print("    fixed, orientation adds nothing to divergence. E8's 18.6° stands")
        print("    as an estimate of irreducible spread, and the diagnosis is")
        print("    confirmed against the strongest pairing this dataset supports.")


if __name__ == "__main__":
    main()
