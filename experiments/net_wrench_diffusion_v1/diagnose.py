#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch

from experiments.contact_conditioned_diffusion_v1.train_pose import geometry_minimum
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from .core import CHANNELS, NetWrenchDenoiser, decode_net_wrench, make_net_targets, sample_ddim
from .train import geometry_payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["args"]
    payload = torch.load(config["cache"], map_location="cpu", weights_only=False)
    training, gravity = make_net_targets(stack(payload["train"], True))
    validation, _ = make_net_targets(stack(payload["validation"], True), gravity)
    gravity = gravity.to(device)
    _, abar = cosine_schedule(config["diffusion_steps"], device)
    model = NetWrenchDenoiser(
        training["condition"].shape[-1], config["frames"], abar,
        checkpoint["token_mean"].to(device), checkpoint["token_scale"].to(device),
        config["width"], config["blocks"], config["refinement_blocks"],
        config["contact_mode"], config["prediction_type"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    condition_mean = checkpoint["condition_mean"].to(device)
    condition_scale = checkpoint["condition_scale"].to(device)
    generator = torch.Generator(device=device).manual_seed(1042)
    minima, frame_penetration, active_gap = [], [], []
    with torch.no_grad():
        for start in range(0, len(validation["token"]), 2):
            source = {key: value[start:start + 2].to(device) for key, value in validation.items()}
            size = len(source["token"])
            batch = {
                key: value[:, None].expand(size, args.samples, *value.shape[1:]).reshape(
                    size * args.samples, *value.shape[1:]
                ) for key, value in source.items()
            }
            condition = (batch["condition"] - condition_mean) / condition_scale
            clean = sample_ddim(
                model, condition, geometry_payload(batch, gravity), batch["oracle_contact"],
                (size * args.samples, config["frames"], CHANNELS), generator,
            )
            physical = clean * checkpoint["token_scale"].to(device) + checkpoint["token_mean"].to(device)
            com, rotation, _, _ = decode_net_wrench(
                physical, batch["observed_com"], batch["observed_rotation"],
                batch["radius"], gravity,
            )
            plane, minimum = geometry_minimum(com[:, None], rotation[:, None], batch)
            plane, minimum = plane[:, 0], minimum[:, 0]
            valid = batch["valid"]
            minima.append(minimum[valid].cpu())
            frame_penetration.append((minimum[valid] < -0.01).cpu())
            active = batch["oracle_contact"] & valid[..., None]
            active_gap.append(plane[active].cpu())
    minimum = torch.cat(minima)
    penetrated = torch.cat(frame_penetration)
    gap = torch.cat(active_gap)
    report = {
        "checkpoint": args.checkpoint, "samples": args.samples,
        "minimum_gap_quantiles": {
            str(q): float(minimum.quantile(q)) for q in (0.0, 0.01, 0.05, 0.25, 0.5, 0.95)
        },
        "frame_penetration_fraction": float(penetrated.float().mean()),
        "active_gap_quantiles": {
            str(q): float(gap.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        },
        "sealed_test_used": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
