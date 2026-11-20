"""E52: how much of E51's 11.62 deg survives a COARSER magnitude correction?

E51 found 11.62 deg available from per-frame oracle turn angles and only 0.72 deg
from the best single global scale. Those are the two extremes, and the gap
between them is the whole question: a per-frame correction needs a value for
every frame of every episode, while a per-episode one needs a single scalar that
the existing E45 feature set might already carry.

So this probe puts the intermediate rungs on the ladder, each an ORACLE at its
own granularity -- the ceiling for a predictor of that shape, not a predictor:

  global scale     one scalar for the whole dataset          (E51's 0.72 deg)
  episode scale    one scalar per episode, best for it
  episode angle    one ANGLE per episode, applied to every frame -- the shape of
                   "predict the final resting turn and hold it"
  frame scale      one scalar per frame                      (equals per-frame
                   oracle angle, E51's 11.62 deg)

Read the episode-scale row first. If it recovers most of the 11.62, the target is
one number per episode and the direction is a regression problem on features that
already exist. If it recovers little, the magnitude varies WITHIN an episode in a
way no per-episode scalar can express, and the per-frame oracle is a mirage --
the correction would need the trajectory, which is the thing being predicted.

Aggregation is frame-weighted throughout, matching E51 exactly, so the global and
frame rows here must reproduce E51's numbers. They are printed as a check.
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
from dino_mechanics_memory.contact_corrector import axis_angle_rotation
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .e51_magnitude_ceiling import log_map

DEG = 180.0 / math.pi


def errors(axis, angle, truth):
    """Per-frame geodesic error, in degrees, of the rotation rebuilt from this
    axis and angle."""
    rebuilt = axis_angle_rotation(axis * angle[..., None])
    return rotation_geodesic(rebuilt, truth) * DEG


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--checkpoint", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--out", default="runs/plan_v3/e52_granularity.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    pool = dataset("new_datasets", load_manifest(args.manifest), "validation",
                   families=("rigid",), seed=42)
    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                     weights_only=False)["model"], strict=True)
    model.eval()

    def subset(p, count):                     # verbatim from e15's main()
        total = len(p)
        if count >= total:
            return [p[i] for i in range(total)]
        stride = total / count
        return [p[int(i * stride)] for i in range(count)]

    episodes = []
    with torch.no_grad():
        for sample in subset(pool, args.episodes):
            batch = to_device(sample, device)
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            axis, angle, _ = log_map(output.rotation[0])
            _, truth_angle, _ = log_map(targets.rotation[0])
            episodes.append({
                "axis": axis[valid], "angle": angle[valid],
                "truth_angle": truth_angle[valid],
                "truth": targets.rotation[0][valid],
            })
            print(f"    episode {len(episodes)}/{args.episodes}", flush=True)

    scales = torch.tensor(np.linspace(0.6, 3.2, 131), dtype=torch.float32)
    frames = sum(int(e["angle"].numel()) for e in episodes)

    def total(per_episode_angle):
        """Frame-weighted mean error given a callable episode -> angles."""
        summed = 0.0
        for episode in episodes:
            summed += float(errors(episode["axis"], per_episode_angle(episode),
                                   episode["truth"]).sum())
        return summed / frames

    base = total(lambda e: e["angle"])
    frame_oracle = total(lambda e: e["truth_angle"])

    # one global scale, fitted frame-weighted over everything
    global_curve = [(float(s), total(lambda e, s=s: e["angle"] * s)) for s in scales]
    global_scale, global_error = min(global_curve, key=lambda r: r[1])

    # one scale per episode, each chosen for that episode
    episode_scale_total, episode_scales = 0.0, []
    for episode in episodes:
        best = min(
            (float(errors(episode["axis"], episode["angle"] * float(s),
                          episode["truth"]).sum()), float(s)) for s in scales
        )
        episode_scale_total += best[0]
        episode_scales.append(best[1])
    episode_scale_error = episode_scale_total / frames

    # one constant ANGLE per episode, each chosen for that episode
    angle_grid = torch.tensor(np.linspace(0.0, math.pi, 121), dtype=torch.float32)
    episode_angle_total, episode_angles = 0.0, []
    for episode in episodes:
        best = min(
            (float(errors(episode["axis"],
                          torch.full_like(episode["angle"], float(a)),
                          episode["truth"]).sum()), float(a)) for a in angle_grid
        )
        episode_angle_total += best[0]
        episode_angles.append(best[1] * DEG)
    episode_angle_error = episode_angle_total / frames

    available = base - frame_oracle
    rows = [
        ("trunk, unmodified", base, None),
        ("one global scale", global_error, global_scale),
        ("one scale per episode", episode_scale_error, None),
        ("one constant angle per episode", episode_angle_error, None),
        ("per-frame oracle angle", frame_oracle, None),
    ]
    print(f"\n  {frames} frames over {len(episodes)} episodes. "
          f"Total available from magnitude alone: {available:.2f} deg\n")
    print(f"  {'correction granularity':<34}{'error':>8}{'gain':>8}{'of avail':>10}")
    for name, value, extra in rows:
        gain = base - value
        share = gain / available if available > 1e-9 else float("nan")
        suffix = f"   ({extra:.2f}x)" if extra is not None else ""
        if name == "trunk, unmodified":
            print(f"  {name:<34}{value:8.2f}{'':>8}{'':>10}")
        else:
            print(f"  {name:<34}{value:8.2f}{gain:+8.2f}{share:9.0%}{suffix}")

    print(f"\n  E51 cross-check: global {global_error:.2f} vs 39.36, "
          f"per-frame {frame_oracle:.2f} vs 28.46")
    spread = np.array(episode_scales)
    print(f"\n  the per-episode optimal scale varies: median {np.median(spread):.2f}x, "
          f"10th-90th {np.percentile(spread, 10):.2f}-{np.percentile(spread, 90):.2f}x")
    print(f"  (a single global scale has to stand in for that whole range)")

    summary = {
        "frames": frames, "episodes": len(episodes),
        "available_degrees": available,
        "trunk_degrees": base,
        "global_scale": global_scale, "global_degrees": global_error,
        "episode_scale_degrees": episode_scale_error,
        "episode_angle_degrees": episode_angle_error,
        "frame_oracle_degrees": frame_oracle,
        "episode_scale_share": (base - episode_scale_error) / available,
        "episode_angle_share": (base - episode_angle_error) / available,
        "episode_scales": episode_scales,
        "episode_angles_degrees": episode_angles,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
