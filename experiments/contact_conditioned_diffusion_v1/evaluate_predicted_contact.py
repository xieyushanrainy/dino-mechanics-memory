#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser
from experiments.diffusion_rigid_trace_v1.train_kubric import stack

from .core import ContextDenoiser, sample_context_ddim
from .train_contact import add_labels
from .train_pose import SplitClearanceDenoiser, evaluate, prepare


@torch.no_grad()
def predict_plans(data, checkpoint, device, batch_size):
    report = checkpoint["report"]
    model_args = report["args"]
    model = ContextDenoiser(
        7, data["condition"].shape[-1], data["contact_token"].shape[1],
        model_args["width"], model_args["blocks"],
        use_boundary_attention=report["boundary_attention"],
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    generator = torch.Generator(device=device).manual_seed(1042)
    plans = []
    for start in range(0, len(data["condition"]), batch_size):
        end = min(start + batch_size, len(data["condition"]))
        condition = data["condition"][start:end].to(device)
        condition = (condition - checkpoint["condition_mean"].to(device)) / checkpoint[
            "condition_scale"
        ].to(device)
        planes = data["boundary_token"][start:end].to(device)
        masks = data["boundary_mask"][start:end].to(device)
        sampled = sample_context_ddim(
            model, condition, (end - start, data["contact_token"].shape[1], 7),
            model_args["diffusion_steps"], generator,
            planes if report["boundary_attention"] else None,
            masks if report["boundary_attention"] else None,
        )
        plans.append(sampled.argmax(-1).cpu())
    return torch.cat(plans)


def load_split_pose(checkpoint, condition_dim, frames, device):
    args = checkpoint["report"]["args"]
    pose = TemporalDenoiser(6, condition_dim, frames, args["width"], args["blocks"])
    clearance = ContextDenoiser(
        1, condition_dim, frames, max(64, args["width"] // 2),
        max(3, args["blocks"] // 2), contact_channels=13, use_boundary_attention=True,
    )
    model = SplitClearanceDenoiser(pose, clearance).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--contact-checkpoint", required=True)
    parser.add_argument("--pose-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    validation = prepare(stack(payload["validation"], True), True, True)
    # add_labels supplies the planner's boundary-token convention.
    validation = add_labels(validation)
    contact_checkpoint = torch.load(args.contact_checkpoint, map_location="cpu", weights_only=False)
    predicted = predict_plans(validation, contact_checkpoint, device, args.eval_batch)
    selected_valid = validation["boundary_mask"].gather(
        1, (predicted - 1).clamp_min(0)
    )
    predicted = torch.where((predicted > 0) & ~selected_valid,
                            torch.zeros_like(predicted), predicted)
    validation["contact_label"] = predicted
    validation["contact_token"] = torch.nn.functional.one_hot(predicted, 7).float() * 2 - 1
    counts = torch.stack([(predicted == index).sum(1) for index in range(1, 7)], 1)
    validation["clearance_label"] = (counts.argmax(1) + 1)[:, None].expand_as(predicted)

    pose_checkpoint = torch.load(args.pose_checkpoint, map_location="cpu", weights_only=False)
    frames = validation["token"].shape[1]
    model = load_split_pose(pose_checkpoint, validation["condition"].shape[-1], frames, device)
    evaluation_args = SimpleNamespace(
        eval_batch=args.eval_batch, samples=args.samples, frames=frames,
        diffusion_steps=pose_checkpoint["report"]["args"]["diffusion_steps"],
        clearance=True, clearance_all_frames=True,
    )
    metrics = evaluate(
        model, validation, pose_checkpoint["token_mean"].to(device),
        pose_checkpoint["token_scale"].to(device),
        pose_checkpoint["condition_mean"].to(device),
        pose_checkpoint["condition_scale"].to(device), evaluation_args, device,
    )
    truth = add_labels(stack(payload["validation"], True))["contact_label"]
    valid = validation["valid"]
    match = ((predicted == truth) & valid).sum() / valid.sum().clamp_min(1)
    binary_match = (((predicted > 0) == (truth > 0)) & valid).sum() / valid.sum().clamp_min(1)
    metrics.update(contact_frame_accuracy=float(match), contact_binary_accuracy=float(binary_match),
                   contact_source="predicted_committed")
    Path(args.output).write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
