"""E37 -- stage 3 step 0: does a rest onset exist, and what is it worth?

Gates the 10-hour stage 3 training run on a free measurement. Four questions:

  1. GT rest onset. The dataset does not carry one -- StageMetadata has
     contact_onset/peak_start/peak_end/recovery_end and nothing about rest --
     so it is derived here from the target trajectory.
  2. Is the hardcoded "last 10 frames are rest" window right? export_best_pipeline
     assumes it and never checked. If onset > T-10 the window contains MOVING
     frames, and the stage D numbers were measured over the wrong span.
  3. Oracle ceiling: give arm A a perfect onset and one pose after it. This is
     exactly what stage 3 buys, with the onset head taken out of the question.
  4. Onset sensitivity: the same thing with the hardcoded T-10 onset. The gap is
     the cost of predicting onset wrongly, which is the plan's stated risk.

Read (2) before (3): if the window assumption is broken, the baseline numbers it
produced need re-reading too.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .mixture_head import chordal_mean

DEG = 180.0 / torch.pi


def rest_onset(rotation, com, radius, mask, rot_threshold, com_fraction):
    """Smallest t with every later frame within threshold of the FINAL pose.

    Scanning backwards makes "rest" absorbing by construction: the first frame
    (from the end) that breaks either tolerance ends the resting segment, so a
    late re-bounce cannot be swallowed by an earlier quiet stretch.
    """
    frames = rotation.shape[0]
    final_rotation, final_com = rotation[-1], com[-1]
    onset = frames - 1
    for t in range(frames - 2, -1, -1):
        if not mask[t]:
            break
        turned = float(rotation_geodesic(rotation[t][None], final_rotation[None])) * DEG
        moved = float((com[t] - final_com).norm()) / max(float(radius), 1e-8)
        if turned > rot_threshold or moved > com_fraction:
            break
        onset = t
    return onset


def committed(rotation, span):
    """One pose for `span`: the chordal mean of the model's own predictions."""
    return chordal_mean(rotation[:, span])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--root", default="new_datasets")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--checkpoint",
                        default="runs/stage12_v3/checkpoints/resume_K1_N4137_kabsch_geodesic.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--rest-window", type=int, default=10,
                        help="the hardcoded assumption being audited")
    parser.add_argument("--com-fraction", type=float, default=0.01)
    parser.add_argument("--out", default="runs/stage12_v3/e37_rest_onset.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    manifest = load_manifest(args.manifest)
    episodes = dataset(args.root, manifest, args.split, families=("rigid",), seed=42)

    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    print(f"  checkpoint step {state.get('step', '?')}  |  {len(episodes)} {args.split} episodes\n")

    thresholds = (0.5, 1.0, 2.0)
    onsets = {t: [] for t in thresholds}
    never_rest = {t: 0 for t in thresholds}
    rows = []

    with torch.no_grad():
        for index, raw in enumerate(episodes):
            batch = to_device(raw, device)
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            frames = targets.rotation.shape[1]
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            radius = float(targets.radius[0])

            per_threshold = {}
            for threshold in thresholds:
                onset = rest_onset(
                    targets.rotation[0], targets.com[0], radius, valid,
                    threshold, args.com_fraction,
                )
                per_threshold[threshold] = onset
                onsets[threshold].append(onset)
                # Only the last frame qualifies -> the object never settles.
                if onset >= frames - 1:
                    never_rest[threshold] += 1

            onset = per_threshold[1.0]
            hardcoded = max(frames - args.rest_window, 0)

            def error_over(rotation, span):
                sel = valid[span]
                if not bool(sel.any()):
                    return None
                value = rotation_geodesic(
                    rotation[:, span], targets.rotation[:, span],
                ) * DEG
                return float((value[0] * sel).sum() / sel.sum())

            everything = slice(0, frames)
            baseline_all = error_over(output.rotation, everything)

            def oracle(onset_index):
                span = slice(onset_index, frames)
                pose = committed(output.rotation, span)
                patched = output.rotation.clone()
                patched[:, span] = pose[:, None]
                return (error_over(patched, everything),
                        error_over(patched, span),
                        error_over(output.rotation, span),
                        error_over(patched, slice(0, onset_index)),
                        error_over(output.rotation, slice(0, onset_index)))

            gt = oracle(onset)
            hard = oracle(hardcoded)

            # Jitter the constraint removes: frame-to-frame change inside rest.
            span = slice(onset, frames)
            inside = output.rotation[0, span]
            jitter = (rotation_geodesic(inside[1:], inside[:-1]) * DEG
                      if inside.shape[0] > 1 else torch.zeros(1))

            rows.append({
                "uid": str(raw.get("uid", index)),
                "frames": frames,
                "onset": {str(k): int(v) for k, v in per_threshold.items()},
                "hardcoded_onset": int(hardcoded),
                "baseline_all": baseline_all,
                "gt_all": gt[0], "gt_rest": gt[1], "raw_rest": gt[2],
                "gt_pre": gt[3], "raw_pre": gt[4],
                "hard_all": hard[0],
                "jitter_mean": float(jitter.mean()), "jitter_max": float(jitter.max()),
            })

    def mean(key):
        values = [r[key] for r in rows if r[key] is not None]
        return sum(values) / max(len(values), 1)

    total = len(rows)
    print("  1. GT REST ONSET  (frame index; T-1 means it never settles)")
    for threshold in thresholds:
        values = sorted(onsets[threshold])
        middle = values[len(values) // 2]
        print(f"     threshold {threshold:>4.1f} deg   median onset {middle:>3d}   "
              f"min {values[0]:>3d}   max {values[-1]:>3d}   "
              f"never rest {never_rest[threshold]}/{total}")

    window = args.rest_window
    inside_count = sum(1 for r in rows if r["onset"]["1.0"] <= r["hardcoded_onset"])
    print(f"\n  2. THE HARDCODED 'last {window} frames' WINDOW  (at 1.0 deg)")
    print(f"     onset <= T-{window} (window inside rest, assumption safe)   "
          f"{inside_count}/{total}  ({100*inside_count/total:.0f}%)")
    print(f"     onset >  T-{window} (window holds MOVING frames, wrong)     "
          f"{total-inside_count}/{total}  ({100*(total-inside_count)/total:.0f}%)")

    print("\n  3. ORACLE CEILING  (perfect onset, one pose after it)")
    print(f"     baseline, all frames          {mean('baseline_all'):6.2f} deg")
    print(f"     one pose after GT onset       {mean('gt_all'):6.2f} deg   "
          f"delta {mean('gt_all') - mean('baseline_all'):+.2f}")
    print(f"       within the resting span     {mean('raw_rest'):6.2f} -> "
          f"{mean('gt_rest'):6.2f}   delta {mean('gt_rest') - mean('raw_rest'):+.2f}")
    print(f"       before onset (must not move){mean('raw_pre'):6.2f} -> "
          f"{mean('gt_pre'):6.2f}   delta {mean('gt_pre') - mean('raw_pre'):+.2f}")

    print("\n  4. ONSET SENSITIVITY  (same constraint, hardcoded onset)")
    print(f"     one pose after T-{window}            {mean('hard_all'):6.2f} deg   "
          f"delta {mean('hard_all') - mean('baseline_all'):+.2f}")
    print(f"     cost of the wrong onset       "
          f"{mean('hard_all') - mean('gt_all'):+.2f} deg")

    print("\n  5. JITTER THE CONSTRAINT REMOVES  (raw, inside GT rest)")
    print(f"     mean {mean('jitter_mean'):.2f} deg   mean-of-max "
          f"{mean('jitter_max'):.2f} deg   -> 0.00 by construction")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "checkpoint": args.checkpoint, "split": args.split,
        "episodes": total, "rest_window": window,
        "never_rest": {str(k): v for k, v in never_rest.items()},
        "window_assumption_safe": inside_count,
        "summary": {k: mean(k) for k in (
            "baseline_all", "gt_all", "gt_rest", "raw_rest", "gt_pre", "raw_pre",
            "hard_all", "jitter_mean", "jitter_max")},
        "rows": rows,
    }, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
