"""E41 (plan V2 step A): how much of the resting pose is just physics?

No training. For each episode it compares, at the final resting frame:

  model          arm A's predicted resting pose
  physics-only   the single most stable orientation on an SO(3) grid, chosen
                 WITHOUT looking at the image at all
  stable oracle  the grid candidate closest to the truth among the stable set --
                 the ceiling for any method that only ever outputs stable poses
  grid oracle    the closest candidate anywhere on the grid, i.e. the resolution
                 limit, reported so the two oracles above can be read honestly

The gate: a learned density head has to beat `physics-only` on held-out data. If
it cannot, the resting pose is not image-predictable and the honest result is
that null plus the distributional reframing, not a lower number.

Reported under the metrics the plan commits to: mean AND median error, accuracy
within a threshold, turn-magnitude ratio, and the unstable rate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from experiments.angular_contact_expert_v1.support_polygon import frame_margin
from .e15_mixture_head import build, to_device
from .e37_rest_onset import rest_onset
from .so3_density import so3_grid, seated_heights, geodesic_degrees


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--root", default="new_datasets")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--checkpoint",
                        default="runs/stage12_v3/checkpoints/resume_K1_N4137_kabsch_geodesic.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--grid", type=int, default=32768)
    parser.add_argument("--stable-percentile", type=float, default=1.0,
                        help="lowest X%% of seated heights counts as the stable set")
    parser.add_argument("--threshold", type=float, default=30.0,
                        help="degrees, for accuracy@threshold")
    parser.add_argument("--out", default="runs/plan_v2/e41_physics_floor.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    episodes = dataset(args.root, load_manifest(args.manifest), args.split,
                       families=("rigid",), seed=42)
    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    grid = so3_grid(args.grid, seed=0, dtype=torch.float64)
    identity = torch.eye(3, dtype=torch.float64)[None]
    print(f"  grid {args.grid} rotations | checkpoint step {state.get('step','?')} "
          f"| {len(episodes)} {args.split} episodes", flush=True)

    rows = []
    skipped = 0
    with torch.no_grad():
        for index, raw in enumerate(episodes):
            batch = to_device(raw, device)
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            frames = targets.rotation.shape[1]
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            onset = rest_onset(targets.rotation[0], targets.com[0],
                               float(targets.radius[0]), valid, 1.0, 0.01)
            if onset >= frames - 1:
                skipped += 1
                continue

            boundaries = ({key: batch[key] for key in BOUNDARY_KEYS}
                          if all(key in batch for key in BOUNDARY_KEYS)
                          else floor_as_boundary(batch["floor_z"]))
            normal = F.normalize(boundaries["boundary_normal"], dim=-1,
                                 eps=1e-8)[0, 0].double()
            shape, _, radius_all = centered_reference(batch["x1"], batch["input_mask"])
            cloud = shape[0].double()
            mask = batch["input_mask"][0].bool()
            radius = float(radius_all[0])
            final = frames - 1
            truth = targets.rotation[0, final].double()
            predicted = output.rotation[0, final].double()
            com = output.com[0, final].double()

            heights = seated_heights(cloud, grid, normal, mask)
            physics = grid[heights.argmin()]

            cutoff = torch.quantile(heights, args.stable_percentile / 100.0)
            stable_set = grid[heights <= cutoff]
            to_truth = geodesic_degrees(grid, truth[None])
            stable_error = float(geodesic_degrees(stable_set, truth[None]).min())
            grid_error = float(to_truth.min())

            def margin_of(rotation):
                position = (com[None] + cloud @ rotation).numpy()
                return frame_margin(position, com.numpy(), mask.numpy(),
                                    normal.numpy(), radius)[0]

            def turn(rotation):
                return float(geodesic_degrees(rotation[None], identity))

            rows.append({
                "uid": str(raw.get("uid", index)),
                "onset": int(onset),
                "truth_turn": turn(truth),
                "model_error": float(geodesic_degrees(predicted[None], truth[None])),
                "model_turn": turn(predicted),
                "model_unstable": bool(margin_of(predicted) > 0),
                "physics_error": float(geodesic_degrees(physics[None], truth[None])),
                "physics_turn": turn(physics),
                "physics_unstable": bool(margin_of(physics) > 0),
                "stable_oracle_error": stable_error,
                "grid_oracle_error": grid_error,
                "stable_set_size": int(stable_set.shape[0]),
            })
            if len(rows) % 20 == 0:
                print(f"    scored {len(rows)}", flush=True)

    def column(key):
        return np.array([r[key] for r in rows], dtype=float)

    truth_turn = column("truth_turn")
    print(f"\n  {len(rows)} episodes scored, {skipped} skipped (never rest)\n")
    header = f"  {'':<16}{'mean':>8}{'median':>8}{f'acc@{args.threshold:.0f}':>9}{'turn':>8}{'turn/GT':>9}{'unstable':>10}"
    print(header)
    for label, prefix in (("model (arm A)", "model"), ("physics-only", "physics")):
        error, turn = column(f"{prefix}_error"), column(f"{prefix}_turn")
        unstable = column(f"{prefix}_unstable")
        print(f"  {label:<16}{error.mean():8.2f}{np.median(error):8.2f}"
              f"{(error <= args.threshold).mean():9.0%}{turn.mean():8.2f}"
              f"{turn.mean()/truth_turn.mean():9.3f}{unstable.mean():10.0%}")
    print(f"  {'GT':<16}{0.0:8.2f}{0.0:8.2f}{1.0:9.0%}{truth_turn.mean():8.2f}"
          f"{1.0:9.3f}{0.0:10.0%}")
    stable_oracle, grid_oracle = column("stable_oracle_error"), column("grid_oracle_error")
    print(f"\n  ceilings (what a perfect selector could reach)")
    print(f"    stable-set oracle   {stable_oracle.mean():6.2f} mean  "
          f"{np.median(stable_oracle):6.2f} median   "
          f"(stable set {column('stable_set_size').mean():.0f} candidates)")
    print(f"    whole-grid oracle   {grid_oracle.mean():6.2f} mean  "
          f"{np.median(grid_oracle):6.2f} median   (grid resolution limit)")

    model_error, physics_error = column("model_error"), column("physics_error")
    print(f"\n  VERDICT")
    print(f"    physics-only beats the model on {100*(physics_error < model_error).mean():.0f}% "
          f"of episodes ({physics_error.mean() - model_error.mean():+.2f} deg on the mean)")
    headroom = physics_error.mean() - stable_oracle.mean()
    print(f"    headroom for a learned head between the physics floor and the "
          f"stable oracle: {headroom:.2f} deg")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "grid": args.grid, "episodes": len(rows), "skipped": skipped,
        "stable_percentile": args.stable_percentile,
        "summary": {key: float(column(key).mean()) for key in (
            "model_error", "model_turn", "model_unstable",
            "physics_error", "physics_turn", "physics_unstable",
            "stable_oracle_error", "grid_oracle_error", "truth_turn")},
        "rows": rows,
    }, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
