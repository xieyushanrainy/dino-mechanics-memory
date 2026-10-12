#!/usr/bin/env python3
"""Exact support-polygon audit for K2 and the selected K5b hybrid."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.angular_contact_expert_v1.support_polygon import frame_margin
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule, sample_ddpm
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from experiments.rotation_rigid_prior_twopass_v1.probes.e44_stable_modes import (
    angle_between,
    stable_support_faces,
)

from .core import decode, make_targets, sample_x0
from .train import repeat


def support_rows(reference, radius, rotation, rest):
    """Return per-sample rest-frame margins and degeneracy flags."""
    normal = np.array([0.0, 0.0, 1.0])
    mask = np.ones(len(reference), dtype=bool)
    output = []
    for sample_rotation in rotation:
        margins, degenerate = [], []
        for frame in np.flatnonzero(rest):
            position = reference @ sample_rotation[frame]
            margin, posed = frame_margin(
                position, np.zeros(3), mask, normal, radius, contact_band=0.05,
            )
            margins.append(float(margin)); degenerate.append(not posed)
        output.append((margins, degenerate))
    return output


def summarize(records):
    if not records:
        return {}
    terminal = np.array([row["terminal_margin"] for row in records])
    frames = np.concatenate([np.asarray(row["margins"]) for row in records])
    degenerate = np.concatenate([np.asarray(row["degenerate"]) for row in records])
    return {
        "episodes": len(records),
        "rest_frames": int(len(frames)),
        "unstable_frame_fraction": float((frames > 0).mean()),
        "degenerate_frame_fraction": float(degenerate.mean()),
        "terminal_unstable_fraction": float((terminal > 0).mean()),
        "mean_margin_radii": float(frames.mean()),
        "median_margin_radii": float(np.median(frames)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--base", default="runs/diffusion_rigid_trace_v1/kubric_se3_full_rngfixed.pt")
    parser.add_argument("--motion", default="runs/kubric_clearance_diffusion_v1/K2_clearance_3000_step2500.pt")
    parser.add_argument("--output", default="runs/kubric_support_diffusion_v1/S0_support_audit.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1042)
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    validation = make_targets(stack(payload["validation"], True))
    frames = validation["token"].shape[1]
    base_state = torch.load(args.base, map_location=device, weights_only=False)
    base = TemporalDenoiser(6, validation["condition"].shape[-1], frames).to(device)
    base.load_state_dict(base_state["model"]); base.eval()
    motion_state = torch.load(args.motion, map_location=device, weights_only=False)
    motion = TemporalDenoiser(6, validation["condition"].shape[-1], frames).to(device)
    motion.load_state_dict(motion_state["model"]); motion.eval()
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    records = {"ground_truth": [], "k2_joint": [], "k5b_hybrid": []}
    rotation_totals = {"k2_joint": 0.0, "k5b_hybrid": 0.0}
    episode_count = 0
    oracle_tilt, stable_modes = [], []
    with torch.no_grad():
        for start in range(0, len(validation["token"]), args.eval_batch):
            source_cpu = {key: value[start:start + args.eval_batch] for key, value in validation.items()}
            source = {key: value.to(device) for key, value in source_cpu.items()}
            size = len(source["token"]); batch = repeat(source, args.samples)
            base_condition = ((batch["condition"] - base_state["condition_mean"].to(device))
                              / base_state["condition_scale"].to(device))
            base_clean = sample_ddpm(base, base_condition, (size * args.samples, frames, 6), 30, generator)
            base_token = (base_clean * base_state["token_scale"].to(device)
                          + base_state["token_mean"].to(device) + batch["prior_token"])
            motion_condition = ((batch["condition"] - motion_state["condition_mean"].to(device))
                                / motion_state["condition_scale"].to(device))
            motion_clean = sample_x0(motion, abar, motion_condition,
                                     (size * args.samples, frames, 6), generator)
            motion_token = (motion_clean * motion_state["token_scale"].to(device)
                            + motion_state["token_mean"].to(device))
            k2_com, k2_rotation, _ = decode(
                motion_token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
                batch["physics_reference"], batch["physics_boundary_point"], batch["physics_boundary_normal"],
            )
            hybrid_token = torch.cat((base_token[..., 3:6], motion_token[..., 3:6]), -1)
            _, hybrid_rotation, _ = decode(
                hybrid_token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
                batch["physics_reference"], batch["physics_boundary_point"], batch["physics_boundary_normal"],
            )
            k2_rotation = k2_rotation.reshape(size, args.samples, frames, 3, 3).cpu()
            hybrid_rotation = hybrid_rotation.reshape(size, args.samples, frames, 3, 3).cpu()
            valid = source_cpu["valid"][:, None]
            for name, predicted in (("k2_joint", k2_rotation), ("k5b_hybrid", hybrid_rotation)):
                error = rotation_geodesic(predicted, source_cpu["rotation"][:, None]) * 180 / math.pi
                per = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
                rotation_totals[name] += float(per.min(1).values.sum())
            episode_count += size

            for local in range(size):
                rest = source_cpu["physics_rest"][local].numpy().astype(bool)
                if not rest.any():
                    continue
                reference = source_cpu["physics_reference"][local].numpy()
                radius = float(source_cpu["radius"][local])
                truth_rotation = source_cpu["rotation"][local].numpy()
                variants = {
                    "ground_truth": truth_rotation[None],
                    "k2_joint": k2_rotation[local].numpy(),
                    "k5b_hybrid": hybrid_rotation[local].numpy(),
                }
                for name, value in variants.items():
                    for sample_index, (margins, degenerate) in enumerate(
                            support_rows(reference, radius, value, rest)):
                        records[name].append({
                            "validation_row": start + local,
                            "sample": sample_index,
                            "margins": margins,
                            "degenerate": degenerate,
                            "terminal_margin": margins[-1],
                        })
                faces, _ = stable_support_faces(reference)
                if len(faces):
                    body_up = truth_rotation[np.flatnonzero(rest)[-1]] @ np.array([0.0, 0.0, 1.0])
                    oracle_tilt.append(float(angle_between(-faces, body_up).min()))
                    stable_modes.append(int(len(faces)))

    # Aggregate samples separately from episode-level best-of-eight support coverage.
    result = {name: summarize(rows) for name, rows in records.items()}
    for name in ("k2_joint", "k5b_hybrid"):
        rows = records[name]
        grouped = {}
        for row in rows:
            grouped.setdefault(row["validation_row"], []).append(row)
        result[name]["episode_has_stable_sample"] = float(np.mean([
            any(item["terminal_margin"] <= 0 for item in group) for group in grouped.values()
        ]))
        result[name]["committed_terminal_unstable"] = float(np.mean([
            group[0]["terminal_margin"] > 0 for group in grouped.values()
        ]))
        result[name]["best_rotation_degrees"] = rotation_totals[name] / episode_count
    result["stable_face_oracle"] = {
        "episodes": len(oracle_tilt),
        "mean_modes": float(np.mean(stable_modes)),
        "median_modes": float(np.median(stable_modes)),
        "mean_oracle_tilt_degrees": float(np.mean(oracle_tilt)),
        "median_oracle_tilt_degrees": float(np.median(oracle_tilt)),
        "within_20_degrees": float((np.asarray(oracle_tilt) <= 20).mean()),
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "probe": "kubric_support_audit_v1", "seed": args.seed, "samples": args.samples,
        "result": result, "sealed_test_used": False,
    }, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
