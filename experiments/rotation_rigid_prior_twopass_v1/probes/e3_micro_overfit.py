#!/usr/bin/env python3
"""E3: can the two-pass architecture fit ONE rigid episode's rotation?

Trains from random initialisation on a single episode under several objective
variants. This separates representability/optimisation failure from
generalisation failure: if no arm can drive rotation error toward zero on one
episode it has memorised, the bottleneck is the optimisation path, not data.

Diagnostic only. Writes nothing outside its own output directory.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import (
    dataset,
    load_manifest,
    model_inputs,
    targets_and_stages,
)
from dino_mechanics_memory.training import seed_all

from ..train import build_model
from .variant_losses import VARIANTS, variant_loss


def select_episode(validation, family: str, rank: int):
    """Pick the rank-th largest-rotation episode of the requested family."""
    scored = []
    for index, sample in enumerate(validation):
        if sample["family"] != family:
            continue
        batch = {
            key: (value[None] if torch.is_tensor(value) else [value])
            for key, value in sample.items()
        }
        targets, _ = targets_and_stages(batch)
        from dino_mechanics_memory.canonical_geometry import rotation_geodesic
        eye = torch.eye(3).expand_as(targets.rotation)
        magnitude = float(
            (rotation_geodesic(eye, targets.rotation) * targets.valid_rotation).sum()
            / targets.valid_rotation.sum().clamp_min(1)
        )
        scored.append((magnitude, index, sample))
    scored.sort(key=lambda item: -item[0])
    return scored[rank]


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--family", default="rigid")
    parser.add_argument("--arms", default=",".join(VARIANTS))
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    validation = dataset(args.dataset, manifest, "validation", seed=args.seed)
    magnitude, index, sample = select_episode(validation, args.family, args.rank)
    print(f"episode index={index} family={args.family} "
          f"mean target rotation={magnitude * 180 / 3.14159265:.2f} deg", flush=True)

    batch = {
        key: (value[None].to(device) if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }
    targets, stages = targets_and_stages(batch)
    targets = type(targets)(**{
        field: (value.to(device) if torch.is_tensor(value) else value)
        for field, value in targets.__dict__.items()
    })
    frame_weights = stages.weights[:, 1:].to(device)

    report = {
        "probe": "e3_micro_overfit",
        "episode_index": index,
        "family": args.family,
        "episode_mean_target_rotation_degrees": magnitude * 180 / 3.14159265,
        "steps": args.steps,
        "learning_rate": args.lr,
        "seed": args.seed,
        "arms": {},
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for name in args.arms.split(","):
        variant = VARIANTS[name]
        seed_all(args.seed)
        model = build_model(config, device)
        model.train()
        model.gradient_checkpointing = False
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        history = []
        start = time.time()
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            output = model(**model_inputs(batch))
            total, metrics = variant_loss(
                output, batch, variant, targets,
                rotation_frame_weights=frame_weights,
            )
            total.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                variant.clip if variant.clip != float("inf") else 1e30,
            ))
            optimizer.step()
            if step % 25 == 0 or step == 1:
                metrics["step"] = step
                metrics["grad_norm_preclip"] = norm
                history.append(metrics)
                if step % 200 == 0 or step == 1:
                    print(f"  [{name}] step {step:>4} "
                          f"rot={metrics['rotation_geodesic_degrees']:.2f} deg "
                          f"pred_mag={metrics['predicted_magnitude_degrees']:.2f} "
                          f"tgt_mag={metrics['target_magnitude_degrees']:.2f} "
                          f"|g|={norm:.2f}", flush=True)
        report["arms"][name] = {
            "variant": variant.__dict__,
            "seconds": time.time() - start,
            "history": history,
            "final": history[-1],
        }
        output_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"  [{name}] done in {time.time() - start:.0f}s\n", flush=True)

    print(f"\n{'arm':>18} {'rot_deg':>9} {'pred_mag':>9} {'tgt_mag':>8} "
          f"{'H1':>7} {'H30':>7} {'H59':>7}")
    print("-" * 70)
    for name, arm in report["arms"].items():
        f = arm["final"]
        print(f"{name:>18} {f['rotation_geodesic_degrees']:>9.2f} "
              f"{f['predicted_magnitude_degrees']:>9.2f} "
              f"{f['target_magnitude_degrees']:>8.2f} "
              f"{f.get('error@H1', float('nan')):>7.1f} "
              f"{f.get('error@H30', float('nan')):>7.1f} "
              f"{f.get('error@H59', float('nan')):>7.1f}")


if __name__ == "__main__":
    main()
