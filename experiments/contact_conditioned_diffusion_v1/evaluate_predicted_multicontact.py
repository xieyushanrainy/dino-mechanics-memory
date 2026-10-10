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
from .train_pose import MultiClearanceDenoiser, evaluate, prepare_multi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    p.add_argument("--contact-checkpoint", required=True); p.add_argument("--pose-checkpoint", required=True)
    p.add_argument("--output", required=True); p.add_argument("--device", default="mps")
    p.add_argument("--eval-batch", type=int, default=16); p.add_argument("--samples", type=int, default=8)
    args = p.parse_args(); device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    data = prepare_multi(stack(payload["validation"], True)); frames = data["token"].shape[1]
    truth = data["multi_contact_token"] > 0

    cp = torch.load(args.contact_checkpoint, map_location="cpu", weights_only=False)
    ca = cp["report"]["args"]
    planner = ContextDenoiser(6, data["condition"].shape[-1], frames, ca["width"], ca["blocks"],
                              use_boundary_attention=True).to(device)
    planner.load_state_dict(cp["model"], strict=True); planner.eval()
    generator = torch.Generator(device=device).manual_seed(1042); chunks = []
    with torch.no_grad():
        for start in range(0, len(data["condition"]), args.eval_batch):
            end = min(start + args.eval_batch, len(data["condition"]))
            condition = (data["condition"][start:end].to(device) - cp["condition_mean"].to(device))
            condition /= cp["condition_scale"].to(device)
            sample = sample_context_ddim(
                planner, condition, (end - start, frames, 6), ca["diffusion_steps"], generator,
                data["boundary_token"][start:end].to(device),
                data["boundary_mask"][start:end].to(device),
            )
            chunks.append((sample > 0).cpu())
    predicted = torch.cat(chunks) & data["boundary_mask"][:, None]
    data["multi_contact_token"] = predicted.float() * 2 - 1
    selected = predicted.any(1) & data["boundary_mask"]
    none = ~selected.any(1); first = data["boundary_mask"].long().argmax(1)
    selected[none, first[none]] = True
    data["clearance_plane_mask"] = selected

    pp = torch.load(args.pose_checkpoint, map_location="cpu", weights_only=False); pa = pp["report"]["args"]
    pose = TemporalDenoiser(6, data["condition"].shape[-1], frames, pa["width"], pa["blocks"])
    clearance = ContextDenoiser(6, data["condition"].shape[-1], frames,
                                max(64, pa["width"] // 2), max(3, pa["blocks"] // 2),
                                contact_channels=12, use_boundary_attention=True)
    model = MultiClearanceDenoiser(pose, clearance).to(device)
    model.load_state_dict(pp["model"], strict=True)
    ea = SimpleNamespace(eval_batch=args.eval_batch, samples=args.samples, frames=frames,
                         diffusion_steps=pa["diffusion_steps"], clearance=True,
                         clearance_all_frames=True, multi_clearance=True)
    metrics = evaluate(model, data, pp["token_mean"].to(device), pp["token_scale"].to(device),
                       pp["condition_mean"].to(device), pp["condition_scale"].to(device),
                       ea, device)
    valid = data["valid"][..., None]
    tp = (predicted & truth & valid).sum().float(); fp = (predicted & ~truth & valid).sum().float()
    fn = (~predicted & truth & valid).sum().float()
    corner = (truth.sum(-1) > 1)[..., None]
    metrics["committed_multilabel_f1"] = float(2 * tp / (2 * tp + fp + fn).clamp_min(1))
    metrics["committed_corner_recall"] = float(
        (predicted & truth & corner).sum() / (truth & corner).sum().clamp_min(1)
    )
    metrics["contact_source"] = "predicted_multilabel_committed"
    Path(args.output).write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__": main()
