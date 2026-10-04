"""E42 (plan V2 step C/D prep): cache one resting-pose example per episode.

The density head sits on a FROZEN trunk, so the trunk only ever needs to run
once per episode. Caching its output turns head training from hours into
seconds, which is what makes a real sweep affordable inside the budget.

Per episode we keep what the scorer and the physics prior need:

  feature        pooled trunk hidden at the final frame, plus two EQUIVARIANT
                 summaries -- the cloud's inertia tensor and the observed-motion
                 moment sum_i (p_i (x) dp_i). E33 found mean/attention pooling
                 changes by 0.0000 under a 37 deg turn, so a pooled hidden alone
                 cannot say which way the body is turning; the motion moment can.
  cloud/mask     for the seated-height prior and the stability check
  truth          the GT resting pose, the target
  model          arm A's own resting pose, so the baseline travels with the cache

Episodes still moving at the horizon are skipped: they have no resting pose.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset, load_manifest, model_inputs, targets_and_stages,
)
from dino_mechanics_memory.floor_boundary_graph import BOUNDARY_KEYS, floor_as_boundary
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from .e15_mixture_head import build, to_device
from .e37_rest_onset import rest_onset


def masked_mean(values, mask):
    weight = mask.to(values.dtype)[..., None]
    return (values * weight).sum(-2) / weight.sum(-2).clamp_min(1e-6)


def equivariant_summaries(cloud, step, mask, radius):
    """Inertia tensor and motion moment, both [3,3], normalised and flattened.

    Unlike a pooled hidden these change under rotation, which is the property
    E33 showed the existing readout lacks.
    """
    points = cloud[mask] / max(radius, 1e-8)
    motion = step[mask] / max(radius, 1e-8)
    inertia = points.transpose(0, 1) @ points / max(points.shape[0], 1)
    moment = points.transpose(0, 1) @ motion / max(points.shape[0], 1)
    return torch.cat((inertia.reshape(-1), moment.reshape(-1)))


def save(path, records, skipped, checkpoint="", split=""):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"records": records, "skipped": skipped,
                "feature_dim": int(records[0]["feature"].shape[0]),
                "checkpoint": checkpoint, "split": split}, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--root", default="new_datasets")
    parser.add_argument("--split", required=True)
    parser.add_argument("--checkpoint",
                        default="runs/stage12_v3/checkpoints/resume_K1_N4137_kabsch_geodesic.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cpu",
                        help="mps is much faster for the trunk forward; the cache "
                        "itself is written on the CPU in float32")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    episodes = dataset(args.root, load_manifest(args.manifest), args.split,
                       families=("rigid",), seed=42)
    seed_all(42)
    model = build(config, device, 1, config.model.blocks, "kabsch")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    total = len(episodes) if not args.limit else min(args.limit, len(episodes))
    print(f"  caching {total} {args.split} episodes (trunk step {state.get('step','?')})",
          flush=True)

    records, skipped = [], 0
    with torch.no_grad():
        for index in range(total):
            raw = episodes[index]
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
            normal = F.normalize(boundaries["boundary_normal"], dim=-1, eps=1e-8)[0, 0]
            shape, _, radius_all = centered_reference(batch["x1"], batch["input_mask"])
            mask = batch["input_mask"][0].bool()
            radius = float(radius_all[0])
            final = frames - 1
            step = batch["x1"][0] - batch["x0"][0]

            pooled = masked_mean(output.physical_hidden[0, final][None],
                                 mask[None])[0]
            # predicted pose and spin just before the body settles
            back = max(onset - 4, 0)
            rotation_onset = output.rotation[0, onset]
            rotation_back = output.rotation[0, back]
            relative = rotation_back.transpose(-1, -2) @ rotation_onset
            trace = relative.diagonal().sum()
            angle = ((trace - 1) / 2).clamp(-1.0, 1.0).arccos()
            axis = torch.stack((
                relative[2, 1] - relative[1, 2],
                relative[0, 2] - relative[2, 0],
                relative[1, 0] - relative[0, 1],
            ))
            axis = axis / axis.norm().clamp_min(1e-8)
            extra = equivariant_summaries(shape[0], step, mask, radius)
            records.append({
                "uid": str(raw.get("uid", index)),
                "feature": torch.cat((pooled, extra, normal)).float().cpu(),
                "cloud": shape[0][mask].float().cpu(),
                "normal": normal.float().cpu(),
                "radius": radius,
                "com": output.com[0, final].float().cpu(),
                "truth": targets.rotation[0, final].float().cpu(),
                "model": output.rotation[0, final].float().cpu(),
                "onset": int(onset),
                "up_onset": (rotation_onset @ normal).float().cpu(),
                "up_back": (rotation_back @ normal).float().cpu(),
                "spin_axis": axis.float().cpu(),
                "spin_angle": float(angle),
            })
            if len(records) % 100 == 0:
                print(f"    cached {len(records)}", flush=True)
                # Episode loading dominates the cost (6.68 MB each), so a kill
                # must not throw the work away.
                save(args.out, records, skipped)

    save(args.out, records, skipped, args.checkpoint, args.split)
    print(f"\n  cached {len(records)} episodes, skipped {skipped} (never rest)")
    print(f"  feature dim {records[0]['feature'].shape[0]}")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
