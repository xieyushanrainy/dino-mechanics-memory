#!/usr/bin/env python3
"""Export consensus-selected Kubric trajectories for the official viewer."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule, sample_ddpm
from experiments.diffusion_rigid_trace_v1.train_kubric import stack
from experiments.kubric_multiobject_v1.kubric_data import KUBRIC_DT, KubricObjects
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import enumerate_stable_poses

from .audit_support import support_rows
from .core import decode, make_targets, sample_x0
from .evaluate_support_chart import kinematic_rest_mask, plurality_fallback_choice
from .support_core import decode_support_chart
from .train import repeat
from .train_support_conditioned import add_support_labels, initialize_conditioned


def parse_rows(value: str) -> list[int]:
    rows = [int(item) for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("--rows must contain distinct validation indices")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--base", default="runs/diffusion_rigid_trace_v1/kubric_se3_full_rngfixed.pt")
    parser.add_argument("--motion", default="runs/kubric_clearance_diffusion_v1/K2_clearance_3000_step2500.pt")
    parser.add_argument("--conditioned", default="runs/kubric_support_diffusion_v1/S2b_oracle_chart_joint_2000_step500.pt")
    parser.add_argument("--shared", default="",
                        help="One shared denoiser checkpoint for both proposal and support-conditioned passes")
    parser.add_argument("--dataset", default="new_datasets/kubric_data/dino_train")
    parser.add_argument("--output", default="exports/kubric_support_diffusion_v1/S7_official")
    parser.add_argument("--rows", type=parse_rows, default=parse_rows("45,190,790"))
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--rejected-fallback", choices=("sample0", "plurality"), default="sample0")
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    validation = add_support_labels(make_targets(stack(payload["validation"], True)))
    rows = args.rows
    data = {key: value[rows] for key, value in validation.items()}
    frames = data["token"].shape[1]

    shared = shared_state = None
    base = base_state = motion = motion_state = None
    if args.shared:
        shared_state = torch.load(args.shared, map_location=device, weights_only=False)
        shared = TemporalDenoiser(6, data["condition"].shape[-1] + 5, frames).to(device)
        shared.load_state_dict(shared_state["model"]); shared.eval()
        conditioned, conditioned_state = shared, shared_state
        model_name = f"shared support-chart diffusion, {args.samples} samples, four-vote kinematic consensus"
    else:
        base_state = torch.load(args.base, map_location=device, weights_only=False)
        base = TemporalDenoiser(6, data["condition"].shape[-1], frames).to(device)
        base.load_state_dict(base_state["model"]); base.eval()
        motion_state = torch.load(args.motion, map_location=device, weights_only=False)
        motion = TemporalDenoiser(6, data["condition"].shape[-1], frames).to(device)
        motion.load_state_dict(motion_state["model"]); motion.eval()
        conditioned_state = torch.load(args.conditioned, map_location=device, weights_only=False)
        conditioned = initialize_conditioned(motion_state, data["condition"].shape[-1], frames, device)
        conditioned.load_state_dict(conditioned_state["model"]); conditioned.eval()
        model_name = f"S7 support-chart diffusion, {args.samples} samples, four-vote kinematic consensus"

    source = {key: value.to(device) for key, value in data.items()}
    batch = repeat(source, args.samples)
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        if shared is not None:
            motion_condition = ((batch["condition"] - shared_state["condition_mean"].to(device))
                                / shared_state["condition_scale"].to(device))
            null_plan = torch.zeros(len(rows) * args.samples, 5, device=device)
            null_plan[:, 4] = 1.0
            proposal_clean = sample_x0(
                shared, abar, torch.cat((motion_condition, null_plan), -1),
                (len(rows) * args.samples, frames, 6), generator,
            )
            token = (proposal_clean * shared_state["token_scale"].to(device)
                     + shared_state["token_mean"].to(device))
        else:
            condition = ((batch["condition"] - base_state["condition_mean"].to(device))
                         / base_state["condition_scale"].to(device))
            base_clean = sample_ddpm(base, condition, (len(rows) * args.samples, frames, 6), 30, generator)
            base_token = (base_clean * base_state["token_scale"].to(device)
                          + base_state["token_mean"].to(device) + batch["prior_token"])
            motion_condition = ((batch["condition"] - motion_state["condition_mean"].to(device))
                                / motion_state["condition_scale"].to(device))
            motion_clean = sample_x0(motion, abar, motion_condition,
                                     (len(rows) * args.samples, frames, 6), generator)
            motion_token = (motion_clean * motion_state["token_scale"].to(device)
                            + motion_state["token_mean"].to(device))
            token = torch.cat((base_token[..., 3:6], motion_token[..., 3:6]), -1)
        raw_com, raw_rotation, raw_clearance = decode(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"],
        )

        raw_rotation_grouped = raw_rotation.reshape(len(rows), args.samples, frames, 3, 3)
        selected_up = torch.zeros(len(rows), args.samples, 3, device=device)
        support_face_index = torch.full(
            (len(rows), args.samples), -1, device=device, dtype=torch.long,
        )
        for local in range(len(rows)):
            poses = [pose for pose in enumerate_stable_poses(
                data["physics_reference"][local].numpy()) if pose["stable"]]
            candidates = torch.tensor(np.stack([-pose["normal"] for pose in poses]),
                                      device=device, dtype=raw_rotation.dtype)
            terminal_up = raw_rotation_grouped[local, :, -1, :, 2]
            face = (terminal_up @ candidates.T).argmax(-1)
            support_face_index[local] = face
            selected_up[local] = candidates[face]
        selected_up = selected_up.reshape(len(rows) * args.samples, 3)

        rest_mask = kinematic_rest_mask(
            raw_com, raw_rotation, raw_clearance, batch["observed_com"],
            batch["observed_rotation"], batch["radius"], 0.05, 10.0, 2,
        )
        plan = batch["support_condition"].clone()
        plan[..., :3] = selected_up
        plan[..., 3] = rest_mask.any(-1).to(plan.dtype)
        onset = torch.full((len(plan),), frames - 1, device=device, dtype=torch.long)
        active = rest_mask.any(-1)
        onset[active] = rest_mask[active].to(torch.int64).argmax(-1)
        plan[..., 4] = onset.to(plan.dtype) / max(frames - 1, 1)
        augmented = torch.cat((motion_condition, plan), -1)
        clean = sample_x0(conditioned, abar, augmented,
                          (len(rows) * args.samples, frames, 6), generator)
        token = (clean * conditioned_state["token_scale"].to(device)
                 + conditioned_state["token_mean"].to(device))
        raw_com, raw_rotation, raw_clearance = decode(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"],
        )
        rest_mask = kinematic_rest_mask(
            raw_com, raw_rotation, raw_clearance, batch["observed_com"],
            batch["observed_rotation"], batch["radius"], 0.05, 10.0, 2,
        )
        com, rotation, clearance = decode_support_chart(
            token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
            batch["physics_reference"], batch["physics_boundary_point"],
            batch["physics_boundary_normal"], selected_up, rest_mask,
        )

    com = com.reshape(len(rows), args.samples, frames, 3)
    rotation = rotation.reshape(len(rows), args.samples, frames, 3, 3)
    clearance = clearance.reshape(len(rows), args.samples, frames)
    predicted_event = rest_mask.reshape(len(rows), args.samples, frames).any(-1)
    previous = torch.cat((source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
                          com[:, :, :-1]), 2)
    speed = torch.linalg.vector_norm(com - previous, dim=-1) / source["radius"][:, None, None]
    angle = torch.zeros_like(speed)
    angle[:, :, 0] = rotation_geodesic(source["observed_rotation"][:, None], rotation[:, :, 0]) * 180 / math.pi
    angle[:, :, 1:] = rotation_geodesic(rotation[:, :, 1:], rotation[:, :, :-1]) * 180 / math.pi
    tail = max(1, frames // 4)
    score = (speed[..., -tail:].mean(-1) + angle[..., -tail:].mean(-1) / 180
             + clearance[..., -tail:].mean(-1) + 10 * angle.amax(-1) / 180)
    chosen = torch.zeros(len(rows), dtype=torch.long, device=device)
    agreed = predicted_event.sum(1) >= 4
    event_score = score.masked_fill(~predicted_event, torch.inf)
    chosen[agreed] = event_score[agreed].argmin(-1)
    selection_modes = ["approved" if value else "sample0" for value in agreed]
    cluster_votes = [int(value) for value in predicted_event.sum(1)]
    onset_bin = torch.full_like(support_face_index, -1)
    if args.rejected_fallback == "plurality":
        chosen, selection_modes, cluster_votes, onset_bin = plurality_fallback_choice(
            predicted_event, support_face_index,
            rest_mask.reshape(len(rows), args.samples, frames), score, 4,
        )

    dataset = KubricObjects(args.dataset, "validation", observed_frames=2,
                            predict_from=payload["predict_from"], limit=0)
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    summary = []
    for local, row in enumerate(rows):
        sample = dataset[row]
        cached = payload["validation"][row]
        if sample["asset"] != cached["asset"] or str(sample["scene"]) != str(cached["scene"]):
            raise RuntimeError(f"dataset/cache mismatch at validation row {row}")
        sample_index = int(chosen[local])
        active_points = sample["input_mask"].nonzero().flatten()
        point_ids = active_points[torch.linspace(0, len(active_points) - 1, 512).round().long()]
        prefix = torch.stack((sample["x0"][point_ids], sample["x1"][point_ids]))
        truth = sample["target"][:, point_ids]
        reference = data["physics_reference"][local]
        prediction = (com[local, sample_index, :, None].cpu()
                      + torch.einsum("ni,tij->tnj", reference, rotation[local, sample_index].cpu()))
        trajectories = torch.stack((torch.cat((prefix, truth), 0),
                                    torch.cat((prefix, prediction), 0)))
        # Kubric scenes can be several metres from the world origin while the
        # official point renderer draws a finite floor patch around the origin.
        # An x/y-only translation keeps clearance and all relative motion exact
        # while making the physical floor visible beneath both trajectories.
        pre_lower = trajectories.amin((0, 1, 2)); pre_upper = trajectories.amax((0, 1, 2))
        xy_offset = 0.5 * (pre_lower[:2] + pre_upper[:2])
        trajectories[..., :2] -= xy_offset
        directory = output / f"example_{local + 1:02d}_row_{row:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "trajectory.npz",
                            point_positions=trajectories.numpy().astype(np.float32, copy=False),
                            point_active=np.ones(trajectories.shape[:-1], dtype=bool),
                            times=np.arange(trajectories.shape[1], dtype=np.float32) * KUBRIC_DT)
        (directory / "metadata.json").write_text(json.dumps({
            "save_fps": 12,
            "coordinate_system": {"floor_z_m": 0.0, "up_axis": "+Z", "units": "metres"},
            "boundary_conditions": {"floor_z_m": 0.0, "physical_colliders": ["floor"]},
        }, indent=2) + "\n")
        lower = trajectories.amin((0, 1, 2)); upper = trajectories.amax((0, 1, 2))
        truth_valid = data["valid"][local]
        rotation_error = rotation_geodesic(rotation[local, sample_index].cpu(),
                                            data["rotation"][local]) * 180 / math.pi
        gt_rest = data["physics_rest"][local].numpy().astype(bool)
        margin = support_rows(reference.numpy(), float(data["radius"][local]),
                              rotation[local, sample_index:sample_index + 1].cpu().numpy(), gt_rest)[0][0]
        record = {
            "validation_row": row, "asset": sample["asset"], "scene": str(sample["scene"]),
            "sample_index": sample_index, "consensus_votes": int(predicted_event[local].sum()),
            "consensus_accepted": bool(agreed[local]),
            "selection_mode": selection_modes[local],
            "plurality_cluster_votes": cluster_votes[local],
            "support_face_index": int(support_face_index[local, sample_index]),
            "rest_onset_bin": int(onset_bin[local, sample_index]),
            "rotation_error_degrees": float((rotation_error * truth_valid).sum() / truth_valid.sum()),
            "tail_speed_radius_per_frame": float(speed[local, sample_index, -tail:].mean()),
            "maximum_step_angle_degrees": float(angle[local, sample_index].max()),
            "mean_clearance_radius": float(clearance[local, sample_index].mean()),
            "terminal_support_margin_radius": float(margin[-1]) if margin else None,
            "visualization_xy_offset": [float(x) for x in xy_offset],
            "camera_target": [float(x) for x in (lower + upper) / 2],
            "camera_scale": max(float((upper - lower).max()), 0.25),
            "sealed_test_used": False,
        }
        (directory / "trajectory.npz.json").write_text(json.dumps(record, indent=2) + "\n")
        summary.append(record)
    (output / "summary.json").write_text(json.dumps({
        "model": model_name,
        "shared_checkpoint": str(Path(args.shared).resolve()) if args.shared else None,
        "oracle_assisted_inference": False,
        "support_face_mode": "nearest-generated-stable-face",
        "rest_onset_mode": "kinematic",
        "rejected_fallback": args.rejected_fallback,
        "seed": args.seed, "examples": summary, "sealed_test_used": False,
    }, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
