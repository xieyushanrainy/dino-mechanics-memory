#!/usr/bin/env python3
"""Matched deployable rollout evaluation for shared floor and G1 scene models."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from experiments.kubric_clearance_diffusion_v1.core import decode, make_targets
from experiments.kubric_clearance_diffusion_v1.evaluate_support_chart import (
    kinematic_rest_mask,
    plurality_fallback_choice,
)
from experiments.kubric_clearance_diffusion_v1.support_core import decode_support_chart
from experiments.kubric_clearance_diffusion_v1.train import repeat
from experiments.kubric_clearance_diffusion_v1.train_support_conditioned import (
    add_support_labels,
)
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import (
    enumerate_stable_poses,
)

from .model import (
    GenericColliderDenoiser,
    ProtectedContactTimingDenoiser,
    ProtectedSceneResidualDenoiser,
    ProtectedRestMaskedTangentialDenoiser,
    ProtectedTangentialSceneDenoiser,
    ProtectedTemporalSceneDenoiser,
)
from .train_scene_adapter import prepare


DEG = 180 / math.pi


@torch.no_grad()
def sample_x0(model, generic, abar, condition, batch, shape, generator):
    x = torch.randn(shape, device=condition.device, generator=generator)
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((shape[0],), index, device=condition.device, dtype=torch.long)
        if generic:
            clean = model(
                x, step, condition, batch["collider_token"], batch["collider_mask"],
                batch["scene_points"], batch["scene_point_mask"],
                batch["scene_object_mask"],
            )
        else:
            clean = model(x, step, condition)
        clean = clean.clamp(-6, 6)
        a = abar[index]
        epsilon = (x - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
        if index:
            x = torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon
        else:
            x = clean
    return x


def masked_mean(value, mask):
    return (value * mask).sum(-1) / mask.sum(-1).clamp_min(1)


@torch.no_grad()
def evaluate(model, state, generic, validation, args, device):
    model.eval()
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    records = []
    modes = {"approved": 0, "plurality": 0, "zero_rest": 0}
    for start in range(0, len(validation["token"]), args.eval_batch):
        source_cpu = {
            key: value[start:start + args.eval_batch] for key, value in validation.items()
        }
        source = {key: value.to(device) for key, value in source_cpu.items()}
        if generic and state.get("args", {}).get("disable_object_proxies", False):
            source["collider_mask"][:, 1:] = False
        size = len(source["token"])
        batch = repeat(source, args.samples)
        base = ((batch["condition"] - state["condition_mean"].to(device))
                / state["condition_scale"].to(device))
        null = torch.zeros(size * args.samples, 5, device=device)
        null[:, 4] = 1
        proposal = sample_x0(
            model, generic, abar, torch.cat((base, null), -1), batch,
            (size * args.samples, args.frames, 6), generator,
        )
        token = proposal * state["token_scale"].to(device) + state["token_mean"].to(device)
        raw_com, raw_rotation, raw_clearance = decode(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"],
        )
        raw_rotation_grouped = raw_rotation.reshape(size, args.samples, args.frames, 3, 3)
        support_up = torch.zeros(size, args.samples, 3, device=device)
        support_face = torch.full((size, args.samples), -1, dtype=torch.long, device=device)
        for local in range(size):
            poses = [item for item in enumerate_stable_poses(
                source_cpu["physics_reference"][local].numpy()) if item["stable"]]
            if not poses:
                support_up[local, :, 2] = 1
                continue
            candidates = torch.tensor(
                np.stack([-item["normal"] for item in poses]),
                device=device, dtype=raw_rotation.dtype,
            )
            face = (raw_rotation_grouped[local, :, -1, :, 2] @ candidates.T).argmax(-1)
            support_face[local] = face
            support_up[local] = candidates[face]
        support_up = support_up.reshape(size * args.samples, 3)
        rest = kinematic_rest_mask(
            raw_com, raw_rotation, raw_clearance, batch["observed_com"],
            batch["observed_rotation"], batch["radius"], 0.02, 2.0, 3,
        )
        plan = batch["support_condition"].clone()
        plan[..., :3] = support_up
        plan[..., 3] = rest.any(-1).to(plan.dtype)
        onset = torch.full((len(plan),), args.frames - 1, device=device, dtype=torch.long)
        active = rest.any(-1)
        onset[active] = rest[active].to(torch.int64).argmax(-1)
        plan[..., 4] = onset.to(plan.dtype) / max(args.frames - 1, 1)
        clean = sample_x0(
            model, generic, abar, torch.cat((base, plan), -1), batch,
            (size * args.samples, args.frames, 6), generator,
        )
        token = clean * state["token_scale"].to(device) + state["token_mean"].to(device)
        raw_com, raw_rotation, raw_clearance = decode(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"],
        )
        rest = kinematic_rest_mask(
            raw_com, raw_rotation, raw_clearance, batch["observed_com"],
            batch["observed_rotation"], batch["radius"], 0.02, 2.0, 3,
        )
        com, rotation, clearance = decode_support_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], support_up, rest,
        )
        com = com.reshape(size, args.samples, args.frames, 3)
        rotation = rotation.reshape(size, args.samples, args.frames, 3, 3)
        clearance = clearance.reshape(size, args.samples, args.frames)
        rest = rest.reshape(size, args.samples, args.frames)
        valid = source["valid"][:, None]
        rotation_error = rotation_geodesic(rotation, source["rotation"][:, None]) * DEG
        com_error = torch.linalg.vector_norm(com - source["com"][:, None], dim=-1)
        previous = torch.cat((
            source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
            com[:, :, :-1],
        ), 2)
        speed = torch.linalg.vector_norm(com - previous, dim=-1) / source["radius"][:, None, None]
        angle = torch.zeros_like(speed)
        angle[:, :, 0] = rotation_geodesic(
            source["observed_rotation"][:, None], rotation[:, :, 0],
        ) * DEG
        angle[:, :, 1:] = rotation_geodesic(rotation[:, :, 1:], rotation[:, :, :-1]) * DEG
        tail = max(1, args.frames // 4)
        score = (speed[..., -tail:].mean(-1) + angle[..., -tail:].mean(-1) / 180
                 + clearance[..., -tail:].mean(-1) + 0.25 * angle.amax(-1) / 180)
        predicted_event = rest.any(-1)
        chosen, batch_modes, _, _ = plurality_fallback_choice(
            predicted_event, support_face, rest, score, args.minimum_votes,
        )
        for mode in batch_modes:
            modes[mode] += 1
        truth_step = rotation_geodesic(
            source["rotation"][:, 1:], source["rotation"][:, :-1],
        ) * DEG
        for local in range(size):
            choice = int(chosen[local])
            valid_row = source["valid"][local]
            contact = source["object_contact"][local] & valid_row
            rest_truth = source["physics_rest"][local] & valid_row
            per_r = masked_mean(rotation_error[local], valid_row[None])
            per_c = torch.sqrt(masked_mean(com_error[local].square(), valid_row[None]))
            records.append({
                "panel_contact": bool(contact.any()),
                "panel_multi": bool((source["object_contact_neighbours"][local] >= 2).any()),
                "selected_rotation_deg": float(per_r[choice]),
                "selected_com_rmse": float(per_c[choice]),
                "best_rotation_deg": float(per_r.min()),
                "best_com_rmse": float(per_c.min()),
                "interaction_rotation_deg": float(masked_mean(
                    rotation_error[local, choice][None], contact[None],
                )[0]) if bool(contact.any()) else None,
                "interaction_com_rmse": float(torch.sqrt(masked_mean(
                    com_error[local, choice].square()[None], contact[None],
                )[0])) if bool(contact.any()) else None,
                "floor_invalid": bool((clearance[local, choice] < -1e-6).any()),
                "floor_floating": float(masked_mean(
                    (clearance[local, choice] > 0.02).float()[None],
                    (source["physics_contact"][local] & valid_row)[None],
                )[0]),
                "rest_speed": float(masked_mean(
                    speed[local, choice][None], rest_truth[None],
                )[0]),
                "spike": bool(
                    angle[local, choice].amax()
                    / truth_step[local].amax().clamp_min(1e-3) > 3
                ),
                "selection_mode": batch_modes[local],
            })

    def summarize(rows):
        result = {"episodes": len(rows)}
        for key in ("selected_rotation_deg", "selected_com_rmse", "best_rotation_deg",
                    "best_com_rmse", "floor_invalid", "floor_floating", "rest_speed",
                    "spike", "interaction_rotation_deg", "interaction_com_rmse"):
            values = [row[key] for row in rows if row[key] is not None]
            result[key] = float(np.mean(values)) if values else None
        return result

    return {
        "all": summarize(records),
        "future_object_contact": summarize([r for r in records if r["panel_contact"]]),
        "no_future_object_contact": summarize([r for r in records if not r["panel_contact"]]),
        "multi_neighbour_contact": summarize([r for r in records if r["panel_multi"]]),
        "selection_modes": modes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/kubric_generic_boundary_v1/G0_scene_cloud_cache.pt")
    parser.add_argument("--shared", default="runs/kubric_shared_support_diffusion_v1/full_plateau_best.pt")
    parser.add_argument("--generic", default="runs/kubric_generic_boundary_v1/G1_full_best.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--minimum-votes", type=int, default=4)
    args = parser.parse_args()
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    validation = prepare(payload["validation"])
    shared_state = torch.load(args.shared, map_location=device, weights_only=False)
    shared = TemporalDenoiser(6, validation["condition"].shape[-1] + 5, args.frames).to(device)
    shared.load_state_dict(shared_state["model"])
    generic_state = torch.load(args.generic, map_location=device, weights_only=False)
    architecture = generic_state.get("architecture", "")
    if architecture.startswith("protected_rest_masked_"):
        model_class = ProtectedRestMaskedTangentialDenoiser
    elif architecture.startswith("protected_tangential_"):
        model_class = ProtectedTangentialSceneDenoiser
    elif architecture.startswith("protected_contact_timing_"):
        model_class = ProtectedContactTimingDenoiser
    elif architecture.startswith("protected_temporal_"):
        model_class = ProtectedTemporalSceneDenoiser
    elif architecture.startswith("protected_"):
        model_class = ProtectedSceneResidualDenoiser
    else:
        model_class = GenericColliderDenoiser
    generic = model_class(6, validation["condition"].shape[-1] + 5, args.frames).to(device)
    generic.load_state_dict(generic_state["model"])
    result = {
        "shared_floor_baseline": evaluate(
            shared, shared_state, False, validation, args, device,
        ),
        "g1_multiobject_scene": evaluate(
            generic, generic_state, True, validation, args, device,
        ),
        "seed": args.seed, "samples": args.samples,
        "inference": "nearest_face_kinematic_onset_plurality_fallback",
        "sealed_test_used": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
