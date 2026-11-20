#!/usr/bin/env python3
"""E6: is the missing information contact TIMING, or post-contact rotation?

E4 and E5 both showed that a model given the observed angular velocity discards
it: `omega_residual` could not cancel the prior's divergence, and
`omega_integrated` drove its damping gate to 0.002. Both are consistent with a
single explanation -- rotating is only loss-optimal if you know when contact
occurs, so under uncertain contact timing the near-static hedge minimises
expected loss.

This probe tests that explanation without training anything. It scores a family
of parameter-free predictors that are handed the ground-truth contact frame:

    identity            predict no rotation at all (the information-free floor)
    omega_full          integrate the observed omega over the whole horizon
    omega_hold          integrate it until GT contact, then hold orientation
    omega_decay_<g>     integrate it, then decay omega by factor g after contact

If `omega_hold` scores far better than `identity`, the observation already
determines rotation and the only missing ingredient is *when to stop* -- a
concrete, learnable quantity. If it does not, post-contact rotation is not
recoverable from two frames and the problem needs reframing rather than a
better trunk.

Errors are additionally split into pre-contact and post-contact frames, which
localises the residual.

Validation only; the sealed test is never loaded. No weights are updated.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor

from dino_mechanics_memory.canonical_geometry import (
    rotation_geodesic,
    rotation_matrix_to_vector,
    rotation_vector_to_matrix,
)
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.contact_corrector import point_plane_distance
from dino_mechanics_memory.data import (
    dataset,
    load_manifest,
    model_inputs,
    targets_and_stages,
)
from dino_mechanics_memory.model import centered_reference

from ..model import _masked_step_rotation
from ..train import build_model, load_experiment_checkpoint

DEG = 180.0 / torch.pi
KEY_HORIZONS = (1, 8, 16, 30, 40, 59)
CONTACT_THRESHOLD = 0.02


def contact_frame(batch: dict, radius: Tensor) -> tuple[Tensor, Tensor]:
    """First frame whose GT cloud touches any active plane, and the per-frame flag."""
    distance = point_plane_distance(
        batch["target"], batch["boundary_point"], batch["boundary_normal"],
    )
    plane_valid = (
        batch["target_mask"][..., None] & batch["boundary_mask"][:, None, None]
    )
    nearest = distance.masked_fill(~plane_valid, torch.inf).amin((2, 3))
    touching = (nearest / radius[:, None]) <= CONTACT_THRESHOLD
    frames = touching.shape[1]
    index = torch.arange(frames, device=touching.device)
    first = torch.where(
        touching.any(1),
        torch.where(touching, index, torch.full_like(index, frames)).amin(1),
        torch.full((touching.shape[0],), frames, device=touching.device),
    )
    return first, touching


def scaled_prior(omega: Tensor, scale: Tensor) -> Tensor:
    """Exp(scale_t * omega) for a per-frame accumulated scale. [B,3],[B,T]->[B,T,3,3]."""
    return rotation_vector_to_matrix(omega[:, None] * scale[..., None])


def accumulated_scale(
    frames: int, first: Tensor, decay: float, device, dtype,
) -> Tensor:
    """Total integrated omega multiplier at each frame.

    Before contact the multiplier is t (free flight). After contact each further
    step contributes decay**k, so decay=0 reproduces "hold orientation".
    """
    index = torch.arange(1, frames + 1, device=device, dtype=dtype)
    steps = index[None].expand(first.shape[0], frames).clone()
    after = (index[None] - first[:, None].to(dtype)).clamp_min(0.0)
    if decay <= 0.0:
        total = torch.minimum(steps, first[:, None].to(dtype))
    else:
        # sum_{k=1..after} decay**k, in closed form
        geometric = decay * (1.0 - decay ** after) / (1.0 - decay)
        total = torch.minimum(steps, first[:, None].to(dtype)) + geometric
    return total


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("dataset", "manifest", "config", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="optional trained baseline, for a reference row")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--decays", default="0.5,0.8")
    args = parser.parse_args()

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    decays = [float(x) for x in args.decays.split(",") if x]

    model = None
    if args.checkpoint:
        model = build_model(config, device)
        load_experiment_checkpoint(model, args.checkpoint, device)
        model.eval()

    validation = dataset(args.dataset, manifest, "validation", seed=42)
    rows = defaultdict(lambda: defaultdict(list))
    contact_stats = defaultdict(list)

    with torch.inference_mode():
        for index, sample in enumerate(validation):
            batch = {
                key: (value[None].to(device) if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            targets, _ = targets_and_stages(batch)
            _, _, radius = centered_reference(batch["x1"], batch["input_mask"])
            valid = targets.valid_rotation[0]
            frames = targets.rotation.shape[1]

            first, touching = contact_frame(batch, radius)
            observed = _masked_step_rotation(
                batch["x0"], batch["x1"], batch["input_mask"],
            )
            omega = rotation_matrix_to_vector(observed)
            identity = torch.eye(
                3, device=device, dtype=targets.rotation.dtype,
            ).expand_as(targets.rotation)

            predictors = {
                "identity": identity,
                "omega_full": scaled_prior(
                    omega,
                    torch.arange(
                        1, frames + 1, device=device,
                        dtype=targets.rotation.dtype,
                    )[None].expand(1, frames),
                ),
                "omega_hold": scaled_prior(
                    omega,
                    accumulated_scale(
                        frames, first, 0.0, device, targets.rotation.dtype,
                    ),
                ),
            }
            for decay in decays:
                predictors[f"omega_decay_{decay}"] = scaled_prior(
                    omega,
                    accumulated_scale(
                        frames, first, decay, device, targets.rotation.dtype,
                    ),
                )
            if model is not None:
                predicted = model(**model_inputs(batch)).rotation
                predictors["model"] = predicted
                # Oracle upper bound on a contact-aware hybrid: use the free
                # observed-omega prior while airborne, hand over to the trained
                # model once GT contact occurs. Bounds what a perfect
                # contact-timing predictor could buy on top of the model.
                step_index = torch.arange(frames, device=device)
                airborne = (step_index < first[0])[None, :, None, None]
                predictors["hybrid_oracle"] = torch.where(
                    airborne, predictors["omega_full"], predicted,
                )

            step = torch.arange(frames, device=device)
            pre = (step < first[0]) & valid
            post = (step >= first[0]) & valid
            contact_stats["contact_frame"].append(float(first[0]))
            contact_stats["has_contact"].append(
                float(first[0] < frames)
            )

            for name, rotation in predictors.items():
                error = (rotation_geodesic(rotation, targets.rotation) * DEG)[0]
                for family in (sample["family"], "all"):
                    if valid.any():
                        rows[family][name].append(float(error[valid].mean()))
                    if pre.any():
                        rows[family][f"{name}::pre"].append(float(error[pre].mean()))
                    if post.any():
                        rows[family][f"{name}::post"].append(float(error[post].mean()))
                    for horizon in KEY_HORIZONS:
                        if horizon - 1 < frames and valid[horizon - 1]:
                            rows[family][f"{name}@H{horizon}"].append(
                                float(error[horizon - 1])
                            )
            if (index + 1) % 50 == 0:
                print(f"  {index + 1} episodes", flush=True)

    report = {
        "probe": "e6_contact_timing_oracle",
        "split": "validation",
        "sealed_test_used": False,
        "contact_threshold_radius": CONTACT_THRESHOLD,
        "mean_contact_frame": (
            sum(contact_stats["contact_frame"]) / len(contact_stats["contact_frame"])
        ),
        "fraction_with_contact": (
            sum(contact_stats["has_contact"]) / len(contact_stats["has_contact"])
        ),
        "cohorts": {
            family: {
                name: sum(values) / len(values)
                for name, values in metrics.items()
            }
            for family, metrics in rows.items()
        },
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    names = ["identity", "omega_full", "omega_hold"]
    names += [f"omega_decay_{d}" for d in decays]
    if model is not None:
        names.extend(["model", "hybrid_oracle"])
    print(f"\nmean GT contact frame {report['mean_contact_frame']:.1f} / 59, "
          f"{report['fraction_with_contact']:.0%} of episodes contact")
    for family, metrics in report["cohorts"].items():
        print(f"\n=== {family} ===")
        header = (f"{'predictor':>18} {'mean':>7} {'pre':>7} {'post':>7}"
                  + "".join(f"{'H' + str(h):>7}" for h in KEY_HORIZONS))
        print(header)
        print("-" * len(header))
        for name in names:
            nan = float("nan")
            cells = "".join(
                f"{metrics.get(f'{name}@H{h}', nan):>7.1f}" for h in KEY_HORIZONS
            )
            print(f"{name:>18} {metrics.get(name, nan):>7.1f} "
                  f"{metrics.get(f'{name}::pre', nan):>7.1f} "
                  f"{metrics.get(f'{name}::post', nan):>7.1f}{cells}")


if __name__ == "__main__":
    main()
