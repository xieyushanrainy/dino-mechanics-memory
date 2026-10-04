"""E47: the full stable-face readout on Kubric, with a Kubric-trained trunk.

E46 checked the premise model-free and it held (oracle tilt 6.92 deg, acc@20
100%). This closes the loop: does the READOUT -- commit to a hull support face
and apply the minimal tilt correction -- also carry the Objaverse gains over to
a second dataset and a separately trained trunk?

Caches one resting-pose example per Kubric episode, then reuses E45's mode
enumeration and scorer unchanged, so the two datasets differ only in their data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import model_inputs, targets_and_stages
from dino_mechanics_memory.model import centered_reference
from dino_mechanics_memory.training import seed_all

from experiments.kubric_multiobject_v1.k6_mixture_head import build_mixture
from experiments.kubric_multiobject_v1.kubric_data import KubricObjects
from .e37_rest_onset import rest_onset
from .e42_cache_resting import equivariant_summaries, masked_mean, save


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--split", required=True)
    parser.add_argument("--checkpoint", default="runs/kubric_mixture_v1/checkpoints/K1.pt")
    parser.add_argument("--config",
                        default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    data = KubricObjects(args.root, args.split, observed_frames=2)
    seed_all(42)
    model = build_mixture(config, device, 1, args.horizon)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    total = len(data) if not args.limit else min(args.limit, len(data))
    print(f"  Kubric {args.split}: caching {total} of {len(data)} episodes", flush=True)

    records, skipped = [], 0
    with torch.no_grad():
        for index in range(total):
            raw = data[index]
            batch = {key: (value[None].to(device) if torch.is_tensor(value) else value)
                     for key, value in raw.items()}
            targets, _ = targets_and_stages(batch)
            output = model(**model_inputs(batch))
            frames = targets.rotation.shape[1]
            valid = (targets.valid_rotation & batch["target_mask"].any(2))[0]
            onset = rest_onset(targets.rotation[0], targets.com[0],
                               float(targets.radius[0]), valid, 1.0, 0.01)
            if onset >= frames - 1:
                skipped += 1
                continue
            normal = F.normalize(batch["boundary_normal"], dim=-1, eps=1e-8)[0, 0]
            shape, _, radius_all = centered_reference(batch["x1"], batch["input_mask"])
            mask = batch["input_mask"][0].bool()
            radius = float(radius_all[0])
            final = frames - 1
            step = batch["x1"][0] - batch["x0"][0]
            pooled = masked_mean(output.physical_hidden[0, final][None], mask[None])[0]
            extra = equivariant_summaries(shape[0], step, mask, radius)
            back = max(onset - 4, 0)
            rotation_onset, rotation_back = output.rotation[0, onset], output.rotation[0, back]
            relative = rotation_back.transpose(-1, -2) @ rotation_onset
            axis = torch.stack((relative[2, 1] - relative[1, 2],
                                relative[0, 2] - relative[2, 0],
                                relative[1, 0] - relative[0, 1]))
            angle = ((relative.diagonal().sum() - 1) / 2).clamp(-1.0, 1.0).arccos()
            records.append({
                "uid": str(index),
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
                "spin_axis": (axis / axis.norm().clamp_min(1e-8)).float().cpu(),
                "spin_angle": float(angle),
            })
            if len(records) % 100 == 0:
                print(f"    cached {len(records)}", flush=True)
                save(args.out, records, skipped, args.checkpoint, args.split)

    save(args.out, records, skipped, args.checkpoint, args.split)
    print(f"\n  cached {len(records)}, skipped {skipped} (never rest)")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
