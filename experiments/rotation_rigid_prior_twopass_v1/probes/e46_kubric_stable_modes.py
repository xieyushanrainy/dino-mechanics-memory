"""E46: does the stable-face premise hold on Kubric too, or is it Objaverse-only?

Model-free on purpose. The structural claim behind E44/E45 is that the convex
hull's support faces are the right candidate set -- that the true resting tilt
is almost always close to one of them. That claim is about geometry and the
ground truth, so it can be checked on a second dataset without training
anything, which is the cheapest possible generalisation test.

Reports the same quantities as E44 so the two datasets sit side by side.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dino_mechanics_memory.data import targets_and_stages
from dino_mechanics_memory.model import centered_reference

from experiments.kubric_multiobject_v1.kubric_data import KubricObjects
from .e37_rest_onset import rest_onset
from .e44_stable_modes import stable_support_faces, angle_between


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--normal-tolerance", type=float, default=10.0)
    parser.add_argument("--out", default="runs/plan_v2/e46_kubric_stable_modes.json")
    args = parser.parse_args()

    data = KubricObjects(args.root, args.split)
    total = min(args.episodes, len(data))
    print(f"  Kubric {args.split}: {len(data)} episodes, scoring {total}", flush=True)

    rows, skipped, degenerate = [], 0, 0
    for index in range(total):
        raw = data[index]
        batch = {key: (value[None] if torch.is_tensor(value) else value)
                 for key, value in raw.items()}
        targets, _ = targets_and_stages(batch)
        frames = targets.rotation.shape[1]
        valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
        onset = rest_onset(targets.rotation[0], targets.com[0],
                           float(targets.radius[0]), valid, 1.0, 0.01)
        if onset >= frames - 1:
            skipped += 1
            continue
        normal = F.normalize(batch["boundary_normal"], dim=-1,
                             eps=1e-8)[0, 0].double().numpy()
        shape, _, _ = centered_reference(batch["x1"], batch["input_mask"])
        mask = batch["input_mask"][0].bool()
        cloud = shape[0][mask].double().numpy()
        truth = targets.rotation[0, frames - 1].double().numpy()

        faces, margins = stable_support_faces(cloud, args.normal_tolerance)
        if faces.shape[0] == 0:
            degenerate += 1
            continue
        up_faces, up_truth = -faces, truth @ normal
        tilt = angle_between(up_faces, up_truth)
        rows.append({
            "modes": int(faces.shape[0]),
            "oracle_tilt": float(tilt.min()),
            "nearest_basin_tilt": float(tilt[int(angle_between(up_faces, normal).argmin())]),
            "flattest_tilt": float(tilt[int(np.argmin(margins))]),
            "truth_tilt_from_observed": float(angle_between(up_truth[None], normal)[0]),
        })
        if len(rows) % 25 == 0:
            print(f"    scored {len(rows)}", flush=True)

    def column(key):
        return np.array([r[key] for r in rows], dtype=float)

    print(f"\n  {len(rows)} episodes, {skipped} never rest, {degenerate} no stable face\n")
    modes = column("modes")
    print(f"  stable modes per object: mean {modes.mean():.1f}  median {np.median(modes):.0f}  "
          f"max {modes.max():.0f}")
    print(f"  GT resting tilt from observed: {column('truth_tilt_from_observed').mean():.2f} deg\n")
    print(f"  {'TILT (heading-free)':<30}{'mean':>8}{'median':>8}{'acc@20':>8}{'acc@30':>8}")
    for label, key in (("oracle over stable faces", "oracle_tilt"),
                       ("nearest basin (no learning)", "nearest_basin_tilt"),
                       ("flattest face (no learning)", "flattest_tilt")):
        values = column(key)
        print(f"  {label:<30}{values.mean():8.2f}{np.median(values):8.2f}"
              f"{(values<=20).mean():8.0%}{(values<=30).mean():8.0%}")
    oracle = column("oracle_tilt")
    print(f"\n  VERDICT: the exact stable set covers the true resting tilt to "
          f"{oracle.mean():.2f} deg mean / {np.median(oracle):.2f} median, "
          f"acc@20 {(oracle<=20).mean():.0%}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "episodes": len(rows), "skipped": skipped, "degenerate": degenerate,
        "summary": {k: float(column(k).mean()) for k in (
            "modes", "oracle_tilt", "nearest_basin_tilt", "flattest_tilt",
            "truth_tilt_from_observed")},
        "acc20_oracle": float((oracle <= 20).mean()),
        "rows": rows}, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
