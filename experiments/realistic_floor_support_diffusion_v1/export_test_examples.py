#!/usr/bin/env python3
"""Export deployable consensus trajectories for explicitly authorized test UIDs.

This exporter deliberately does not construct training targets, contact labels,
rest labels, oracle support faces, or oracle onset times.  It reads only the two
observed frames, dense geometry/DINO inputs and the known floor representation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.config import V5Config
from dino_mechanics_memory.data import dataset, load_manifest, model_inputs
from dino_mechanics_memory.model import centered_reference
from experiments.diffusion_rigid_trace_v1.core import TemporalDenoiser, cosine_schedule
from experiments.kubric_clearance_diffusion_v1.core import decode, sample_x0
from experiments.kubric_clearance_diffusion_v1.evaluate_support_chart import (
    kinematic_rest_mask,
    plurality_fallback_choice,
)
from experiments.kubric_clearance_diffusion_v1.support_core import decode_support_chart
from experiments.rotation_rigid_prior_twopass_v1.probes.e15_mixture_head import build, to_device
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import enumerate_stable_poses


DEFAULT_UIDS = (
    "4f19436380134ceeb370bb0eb0b7a41d",
    "3ab23db82b9b42e7af8fc1818c01b885",
    "17f21b0a2515455f96ad194ad5be9142",
)


def comma_values(value: str) -> list[str]:
    result = [item.strip() for item in value.split(",") if item.strip()]
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("values must be a non-empty distinct comma-separated list")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/manifests/realistic_floor_rigid_v1.json")
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--checkpoint", default="runs/realistic_floor_support_diffusion_v1/R3_shared_plateau_best.pt")
    parser.add_argument("--trunk", default="runs/plan_v3/seed_armA.pt")
    parser.add_argument("--config", default="experiments/rotation_rigid_prior_twopass_v1/config.json")
    parser.add_argument("--uids", type=comma_values, default=list(DEFAULT_UIDS))
    parser.add_argument("--rollouts", type=comma_values, default=comma_values("0,1,2,3"))
    parser.add_argument("--output", default="video/material_routed_directional_mvp_v4_multibounce_projected")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    rollouts = [int(value) for value in args.rollouts]
    if any(value < 0 or value > 7 for value in rollouts):
        raise ValueError("realistic_1k rollout indices must be in [0, 7]")

    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    test_uids = {row["uid"] for row in manifest["splits"]["test"]}
    unknown = set(args.uids) - test_uids
    if unknown:
        raise ValueError(f"UIDs are not in the sealed test split: {sorted(unknown)}")
    source = dataset(
        args.dataset, manifest, "test", families=("rigid",), seed=42,
        allow_sealed_test=True,
    )
    indices = []
    for uid in args.uids:
        for rollout in rollouts:
            matches = [
                index for index, row in enumerate(source.rows)
                if row["uid"] == uid and row["rollout"] == rollout
            ]
            if len(matches) != 1:
                raise RuntimeError(f"expected one test row for {uid} rollout {rollout}")
            indices.append(matches[0])

    config = V5Config.from_dict(json.loads(Path(args.config).read_text()))
    trunk = build(config, device, 1, config.model.blocks, "kabsch")
    trunk.load_state_dict(torch.load(args.trunk, map_location=device, weights_only=False)["model"])
    trunk.eval()
    for parameter in trunk.parameters():
        parameter.requires_grad_(False)

    records = []
    with torch.no_grad():
        for index in indices:
            sample = source[index]
            batch = to_device(sample, device)
            output = trunk(**model_inputs(batch))
            mask = batch["input_mask"][:, None, :, None].to(output.physical_hidden.dtype)
            condition = (output.physical_hidden * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
            reference, _, radius = centered_reference(batch["x1"], batch["input_mask"])
            active = sample["input_mask"].nonzero().flatten()
            selected = active[
                torch.linspace(0, len(active) - 1, min(512, len(active))).round().long()
            ]
            observed_com = (
                batch["x1"] * batch["input_mask"][..., None]
            ).sum(1) / batch["input_mask"].sum(1, keepdim=True).clamp_min(1)
            records.append({
                "uid": sample["uid"],
                "episode_id": sample["episode_id"],
                "rollout": int(source.rows[index]["rollout"]),
                "condition": condition[0].cpu(),
                "observed_rotation": torch.eye(3),
                "observed_com": observed_com[0].cpu(),
                "radius": radius[0].cpu(),
                "reference": reference[0, selected].cpu(),
                "full_reference": reference[0].cpu(),
                "boundary_point": sample["boundary_point"].cpu(),
                "boundary_normal": sample["boundary_normal"].cpu(),
                "x0": sample["x0"].cpu(),
                "x1": sample["x1"].cpu(),
                "input_mask": sample["input_mask"].cpu(),
                "dt": float(sample["dt"]),
                "metadata": str(source._resolve(source.rows[index], "metadata").resolve()),
            })

    def stack(key: str) -> torch.Tensor:
        return torch.stack([record[key] for record in records]).to(device)

    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    frames = state["model"]["frame"].shape[-1]
    model = TemporalDenoiser(6, records[0]["condition"].numel() + 5, frames).to(device)
    model.load_state_dict(state["model"]); model.eval()
    count = len(records); total = count * args.samples
    condition = stack("condition")
    observed_com = stack("observed_com")
    observed_rotation = stack("observed_rotation")
    radius = stack("radius")
    reference = stack("reference")
    boundary_point = stack("boundary_point")
    boundary_normal = stack("boundary_normal")
    repeat = lambda value: value[:, None].expand(count, args.samples, *value.shape[1:]).reshape(
        total, *value.shape[1:]
    )
    condition = repeat(condition)
    observed_com_r = repeat(observed_com)
    observed_rotation_r = repeat(observed_rotation)
    radius_r = repeat(radius)
    reference_r = repeat(reference)
    boundary_point_r = repeat(boundary_point)
    boundary_normal_r = repeat(boundary_normal)
    normalized = (
        (condition - state["condition_mean"].to(device)) / state["condition_scale"].to(device)
    )
    null_plan = torch.zeros(total, 5, device=device); null_plan[:, 4] = 1
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        proposal = sample_x0(
            model, abar, torch.cat((normalized, null_plan), -1),
            (total, frames, 6), generator,
        )
        proposal = proposal * state["token_scale"].to(device) + state["token_mean"].to(device)
        raw_com, raw_rotation, raw_clearance = decode(
            proposal, observed_com_r, observed_rotation_r, radius_r, reference_r,
            boundary_point_r, boundary_normal_r,
        )
        grouped_rotation = raw_rotation.reshape(count, args.samples, frames, 3, 3)
        support_up = torch.zeros(count, args.samples, 3, device=device)
        support_face = torch.full((count, args.samples), -1, dtype=torch.long, device=device)
        for row in range(count):
            poses = [pose for pose in enumerate_stable_poses(reference[row].cpu().numpy()) if pose["stable"]]
            if not poses:
                raise RuntimeError(f"no stable support face for {records[row]['episode_id']}")
            candidates = torch.tensor(
                np.stack([-pose["normal"] for pose in poses]),
                dtype=raw_rotation.dtype, device=device,
            )
            terminal_up = grouped_rotation[row, :, -1, :, 2]
            face = (terminal_up @ candidates.T).argmax(-1)
            support_face[row] = face
            support_up[row] = candidates[face]
        support_up_r = support_up.reshape(total, 3)
        rest = kinematic_rest_mask(
            raw_com, raw_rotation, raw_clearance, observed_com_r, observed_rotation_r,
            radius_r, 0.05, 10.0, 2,
        )
        plan = torch.zeros(total, 5, device=device)
        plan[:, :3] = support_up_r
        plan[:, 3] = rest.any(-1).to(plan.dtype)
        onset = torch.full((total,), frames - 1, dtype=torch.long, device=device)
        active = rest.any(-1)
        onset[active] = rest[active].to(torch.int64).argmax(-1)
        plan[:, 4] = onset.to(plan.dtype) / max(frames - 1, 1)
        clean = sample_x0(
            model, abar, torch.cat((normalized, plan), -1),
            (total, frames, 6), generator,
        )
        token = clean * state["token_scale"].to(device) + state["token_mean"].to(device)
        raw_com, raw_rotation, raw_clearance = decode(
            token, observed_com_r, observed_rotation_r, radius_r, reference_r,
            boundary_point_r, boundary_normal_r,
        )
        rest = kinematic_rest_mask(
            raw_com, raw_rotation, raw_clearance, observed_com_r, observed_rotation_r,
            radius_r, 0.05, 10.0, 2,
        )
        com, rotation, clearance = decode_support_chart(
            token, observed_com_r, observed_rotation_r, radius_r, reference_r,
            boundary_point_r, boundary_normal_r, support_up_r, rest,
        )

    com = com.reshape(count, args.samples, frames, 3)
    rotation = rotation.reshape(count, args.samples, frames, 3, 3)
    clearance = clearance.reshape(count, args.samples, frames)
    rest = rest.reshape(count, args.samples, frames)
    predicted_event = rest.any(-1)
    previous = torch.cat((
        observed_com[:, None, None].expand(-1, args.samples, -1, -1), com[:, :, :-1],
    ), 2)
    speed = torch.linalg.vector_norm(com - previous, dim=-1) / radius[:, None, None]
    angle = torch.zeros_like(speed)
    angle[:, :, 0] = rotation_geodesic(
        observed_rotation[:, None], rotation[:, :, 0],
    ) * 180 / math.pi
    angle[:, :, 1:] = rotation_geodesic(
        rotation[:, :, 1:], rotation[:, :, :-1],
    ) * 180 / math.pi
    tail = max(1, frames // 4)
    score = (
        speed[..., -tail:].mean(-1) + angle[..., -tail:].mean(-1) / 180
        + clearance[..., -tail:].mean(-1) + angle.amax(-1) / 180
    )
    chosen, modes, cluster_votes, onset_bin = plurality_fallback_choice(
        predicted_event, support_face, rest, score, minimum_votes=4,
    )

    output = Path(args.output).resolve()
    summary = []
    for row, record in enumerate(records):
        sample_index = int(chosen[row])
        future = (
            com[row, sample_index, :, None].cpu()
            + torch.einsum(
                "ni,tij->tnj", record["full_reference"],
                rotation[row, sample_index].cpu(),
            )
        )
        positions = torch.cat((record["x0"][None], record["x1"][None], future), 0)[None]
        active_mask = record["input_mask"][None, None].expand(1, frames + 2, -1)
        directory = output / "test" / "rigid" / record["uid"] / "floor" / f"rollout_{record['rollout']:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        trajectory = directory / "predicted_trajectory.npz"
        np.savez_compressed(
            trajectory,
            point_positions=positions.numpy().astype(np.float32, copy=False),
            point_active=active_mask.numpy(),
            times=np.arange(frames + 2, dtype=np.float32) * record["dt"],
        )
        audit = {
            "uid": record["uid"], "episode_id": record["episode_id"],
            "split": "test", "rollout": record["rollout"],
            "chosen_sample": sample_index, "selection_mode": modes[row],
            "rest_votes": int(predicted_event[row].sum()),
            "plurality_cluster_votes": int(cluster_votes[row]),
            "support_face_index": int(support_face[row, sample_index]),
            "rest_onset_bin": int(onset_bin[row, sample_index]),
            "tail_speed_radius_per_frame": float(speed[row, sample_index, -tail:].mean()),
            "maximum_step_angle_degrees": float(angle[row, sample_index].max()),
            "mean_clearance_radius": float(clearance[row, sample_index].mean()),
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "oracle_assisted_inference": False,
            "sealed_test_authorized_for_rendering": True,
            "metadata": record["metadata"],
            "trajectory": str(trajectory),
        }
        trajectory.with_suffix(".npz.json").write_text(json.dumps(audit, indent=2) + "\n")
        summary.append(audit)
    summary_path = output / "realistic_floor_support_test_render_summary.json"
    summary_path.write_text(json.dumps({
        "model": "realistic_floor_shared_support_diffusion_v1",
        "oracle_assisted_inference": False,
        "support_face_mode": "nearest-generated-stable-face",
        "rest_onset_mode": "kinematic",
        "samples": args.samples, "minimum_votes": 4, "seed": args.seed,
        "records": summary,
    }, indent=2) + "\n")
    print(json.dumps({"summary": str(summary_path), "records": summary}, indent=2))


if __name__ == "__main__":
    main()
