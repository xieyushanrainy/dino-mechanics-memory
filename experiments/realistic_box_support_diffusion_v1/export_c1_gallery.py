#!/usr/bin/env python3
"""Export C1 trajectories for the rigid subset of the original public gallery."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from dino_mechanics_memory.data import dataset, load_manifest
from dino_mechanics_memory.model import centered_reference
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.evaluate_support_chart import (
    kinematic_rest_mask,
    plurality_fallback_choice,
)
from experiments.kubric_clearance_diffusion_v1.train import repeat
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import (
    enumerate_stable_poses,
)

from .core import decode_boundary_chart, plane_features, signed_plane_minimum
from .evaluate import support_badness
from .model import initialize_protected_from_floor, sample_boundary_x0
from .train import prepare


DEG = 180 / math.pi


def gallery_specs(catalog: dict) -> list[dict]:
    specs = []
    for item in catalog["objects"]:
        if item["family"] != "rigid":
            continue
        for boundary, shots in item["environments"].items():
            for shot in shots:
                rollout = int(shot["rollout"])
                specs.append({
                    "split": item["split"],
                    "uid": item["uid"],
                    "boundary": boundary,
                    "rollout": rollout,
                    "scene": f"{item['uid']}__{boundary}__impulse_{rollout}",
                })
    return specs


def load_selected_rows(args, specs: list[dict]) -> list[dict]:
    main = torch.load(args.cache, map_location="cpu", weights_only=False)
    test = torch.load(args.test_cache, map_location="cpu", weights_only=False)
    by_scene = {
        **{row["scene"]: row for row in main["train"]},
        **{row["scene"]: row for row in main["validation"]},
        **{row["scene"]: row for row in test["test"]},
    }
    missing = [spec["scene"] for spec in specs if spec["scene"] not in by_scene]
    if missing:
        raise RuntimeError(f"gallery scenes absent from C1 caches: {missing}")
    return [by_scene[spec["scene"]] for spec in specs]


def source_lookup(args, specs: list[dict]):
    manifest = load_manifest(args.manifest)
    result = {}
    for split in ("train", "validation", "test"):
        pool = dataset(
            args.dataset, manifest, split, families=("rigid",), seed=42,
            allow_sealed_test=split == "test",
        )
        wanted = {spec["scene"] for spec in specs if spec["split"] == split}
        for index, row in enumerate(pool.rows):
            if row["episode_id"] in wanted:
                result[(split, row["episode_id"])] = (pool, index, row)
    missing = [
        (spec["split"], spec["scene"]) for spec in specs
        if (spec["split"], spec["scene"]) not in result
    ]
    if missing:
        raise RuntimeError(f"gallery scenes absent from source dataset: {missing}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="visualisation/publish/catalog.json")
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--test-cache", default="runs/realistic_box_support_diffusion_v1/test_audit_cache.pt")
    parser.add_argument("--floor", default="runs/realistic_floor_support_diffusion_v1/R3_shared_plateau_best.pt")
    parser.add_argument("--checkpoint", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--output", default="c1_visualisation/artifacts")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--support-score-weight", type=float, default=0.1)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    catalog = json.loads(Path(args.catalog).read_text())
    specs = gallery_specs(catalog)
    if len(specs) != 272:
        raise RuntimeError(f"expected the original gallery's 272 rigid cases, got {len(specs)}")
    rows = load_selected_rows(args, specs)
    data = prepare(rows)
    device = torch.device(args.device)
    floor_state = torch.load(args.floor, map_location=device, weights_only=False)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    frames = data["token"].shape[1]
    model = initialize_protected_from_floor(
        floor_state, data["condition"].shape[-1] + 5, frames, device, compact=False,
    )
    model.load_state_dict(state["model"])
    model.eval()
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    selected: list[dict | None] = [None] * len(specs)

    with torch.no_grad():
        for start in range(0, len(specs), args.eval_batch):
            source_cpu = {
                key: value[start:start + args.eval_batch] for key, value in data.items()
            }
            source = {key: value.to(device) for key, value in source_cpu.items()}
            size = len(source["token"])
            batch = repeat(source, args.samples)
            base = (
                (batch["condition"] - state["condition_mean"].to(device))
                / state["condition_scale"].to(device)
            )

            null_plan = torch.zeros(size * args.samples, 5, device=device)
            null_plan[:, 4] = 1
            proposal = sample_boundary_x0(
                model, abar, torch.cat((base, null_plan), -1), batch["plane_features"],
                batch["physics_boundary_mask"], (size * args.samples, frames, 6), generator,
            )
            proposal_token = (
                proposal * state["token_scale"].to(device) + state["token_mean"].to(device)
            )
            raw_com, raw_rotation, _ = decode_boundary_chart(
                proposal_token, batch["observed_com"], batch["observed_rotation"],
                batch["radius"], batch["physics_reference"],
                batch["physics_boundary_point"], batch["physics_boundary_normal"],
                batch["physics_boundary_mask"],
            )
            raw_gap = signed_plane_minimum(
                raw_com, raw_rotation, batch["physics_reference"],
                batch["physics_boundary_point"], batch["physics_boundary_normal"],
                batch["physics_boundary_mask"], batch["radius"],
            ).amin(-1)
            grouped_rotation = raw_rotation.reshape(size, args.samples, frames, 3, 3)
            support_up = torch.zeros(size, args.samples, 3, device=device)
            support_face = torch.full(
                (size, args.samples), -1, dtype=torch.long, device=device,
            )
            support_margin = torch.zeros(size, args.samples, device=device)
            support_area = torch.zeros(size, args.samples, device=device)
            for local in range(size):
                poses = [
                    pose for pose in enumerate_stable_poses(
                        source_cpu["physics_reference"][local].numpy()
                    ) if pose["stable"]
                ]
                candidates = torch.tensor(
                    np.stack([-pose["normal"] for pose in poses]),
                    device=device, dtype=raw_rotation.dtype,
                )
                face = (grouped_rotation[local, :, -1, :, 2] @ candidates.T).argmax(-1)
                support_face[local] = face
                support_up[local] = candidates[face]
                margins = torch.tensor(
                    [pose["margin"] for pose in poses], device=device,
                    dtype=raw_rotation.dtype,
                )
                areas = torch.tensor(
                    [pose["area"] for pose in poses], device=device,
                    dtype=raw_rotation.dtype,
                )
                support_margin[local] = margins[face]
                support_area[local] = areas[face]

            proposal_rest = kinematic_rest_mask(
                raw_com, raw_rotation, raw_gap, batch["observed_com"],
                batch["observed_rotation"], batch["radius"], 0.05, 10.0, 2,
            )
            plan = torch.zeros(size * args.samples, 5, device=device)
            plan[:, :3] = support_up.reshape(-1, 3)
            plan[:, 3] = proposal_rest.any(-1).float()
            onset = torch.full(
                (len(plan),), frames - 1, dtype=torch.long, device=device,
            )
            event = proposal_rest.any(-1)
            onset[event] = proposal_rest[event].long().argmax(-1)
            plan[:, 4] = onset.float() / max(frames - 1, 1)

            clean = sample_boundary_x0(
                model, abar, torch.cat((base, plan), -1), batch["plane_features"],
                batch["physics_boundary_mask"], (size * args.samples, frames, 6), generator,
            )
            token = clean * state["token_scale"].to(device) + state["token_mean"].to(device)
            raw_com, raw_rotation, _ = decode_boundary_chart(
                token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
                batch["physics_reference"], batch["physics_boundary_point"],
                batch["physics_boundary_normal"], batch["physics_boundary_mask"],
            )
            raw_gap = signed_plane_minimum(
                raw_com, raw_rotation, batch["physics_reference"],
                batch["physics_boundary_point"], batch["physics_boundary_normal"],
                batch["physics_boundary_mask"], batch["radius"],
            ).amin(-1)
            rest = kinematic_rest_mask(
                raw_com, raw_rotation, raw_gap, batch["observed_com"],
                batch["observed_rotation"], batch["radius"], 0.05, 10.0, 2,
            )
            com, rotation, feasible = decode_boundary_chart(
                token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
                batch["physics_reference"], batch["physics_boundary_point"],
                batch["physics_boundary_normal"], batch["physics_boundary_mask"],
                support_up.reshape(-1, 3), rest,
            )
            gap = signed_plane_minimum(
                com, rotation, batch["physics_reference"],
                batch["physics_boundary_point"], batch["physics_boundary_normal"],
                batch["physics_boundary_mask"], batch["radius"],
            ).amin(-1)
            com = com.reshape(size, args.samples, frames, 3)
            rotation = rotation.reshape(size, args.samples, frames, 3, 3)
            gap = gap.reshape(size, args.samples, frames)
            feasible = feasible.reshape(size, args.samples, frames)
            rest = rest.reshape(size, args.samples, frames)
            previous = torch.cat((
                source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
                com[:, :, :-1],
            ), 2)
            speed = torch.linalg.vector_norm(com - previous, dim=-1) / source["radius"][:, None, None]
            angle = torch.zeros_like(speed)
            angle[:, :, 0] = rotation_geodesic(
                source["observed_rotation"][:, None], rotation[:, :, 0],
            ) * DEG
            angle[:, :, 1:] = rotation_geodesic(
                rotation[:, :, 1:], rotation[:, :, :-1],
            ) * DEG
            predicted_event = rest.any(-1)
            valid_candidate = ~(gap < -1e-5).any(-1) & feasible.all(-1)
            physics_valid = valid_candidate & predicted_event
            tail = max(1, frames // 4)
            score = (
                speed[..., -tail:].mean(-1)
                + angle[..., -tail:].mean(-1) / 180
                + gap[..., -tail:].clamp_min(0).mean(-1)
                + angle.amax(-1) / 180
                + (~valid_candidate).float() * 100
            )
            score = score + args.support_score_weight * support_badness(
                support_margin, support_area, physics_valid,
            )
            choice, modes, votes, _ = plurality_fallback_choice(
                predicted_event, support_face, rest, score, minimum_votes=4,
            )

            for local in range(size):
                index = start + local
                chosen = int(choice[local])
                selected[index] = {
                    "com": com[local, chosen].cpu(),
                    "rotation": rotation[local, chosen].cpu(),
                    "gap": gap[local, chosen].cpu(),
                    "speed": speed[local, chosen].cpu(),
                    "angle": angle[local, chosen].cpu(),
                    "sample_index": chosen,
                    "selection_mode": modes[local],
                    "rest_votes": int(predicted_event[local].sum()),
                    "consensus_votes": int(votes[local]),
                    "physics_valid": bool(physics_valid[local, chosen]),
                    "support_margin_radius": float(support_margin[local, chosen]),
                    "support_area_fraction": float(support_area[local, chosen]),
                }
            print(f"sampled {min(start + size, len(specs))}/{len(specs)}", flush=True)

    sources = source_lookup(args, specs)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_records = []
    for index, (spec, result) in enumerate(zip(specs, selected)):
        assert result is not None
        pool, source_index, source_row = sources[(spec["split"], spec["scene"])]
        sample = pool[source_index]
        reference, _, _ = centered_reference(sample["x1"][None], sample["input_mask"][None])
        reference = reference[0]
        future = result["com"][:, None] + torch.einsum(
            "ni,tij->tnj", reference, result["rotation"],
        )
        prefix = torch.stack((sample["x0"], sample["x1"]))
        trajectory = torch.cat((prefix, future), 0)[None]
        active = torch.cat((
            sample["input_mask"][None].expand(2, -1), sample["target_mask"],
        ), 0)[None]
        directory = output / spec["split"] / "rigid" / spec["uid"] / spec["boundary"] / f"r{spec['rollout']}"
        directory.mkdir(parents=True, exist_ok=True)
        trajectory_path = directory / "c1_prediction.npz"
        np.savez_compressed(
            trajectory_path,
            point_positions=trajectory.numpy().astype(np.float32, copy=False),
            point_active=active.numpy(),
            times=np.arange(trajectory.shape[1], dtype=np.float32) * float(sample["dt"]),
        )
        valid = sample["target_mask"]
        point_sq = (future - sample["target"]).square().sum(-1)
        point_rmse = torch.sqrt((point_sq * valid).sum() / valid.sum().clamp_min(1))
        target_com = rows[index]["com"]
        frame_valid = rows[index]["valid"]
        com_sq = (result["com"] - target_com).square().sum(-1)
        com_rmse = torch.sqrt(
            (com_sq * frame_valid).sum() / frame_valid.sum().clamp_min(1)
        )
        rotation_error = rotation_geodesic(result["rotation"], rows[index]["rotation"]) * DEG
        rotation_mean = (rotation_error * frame_valid).sum() / frame_valid.sum().clamp_min(1)
        metadata_path = pool._resolve(source_row, "metadata").resolve()
        record = {
            **spec,
            "trajectory": str(trajectory_path),
            "metadata": str(metadata_path),
            "source_rollout": int(source_row["rollout"]),
            "sample_index": result["sample_index"],
            "selection_mode": result["selection_mode"],
            "rest_votes": result["rest_votes"],
            "consensus_votes": result["consensus_votes"],
            "physics_valid": result["physics_valid"],
            "support_margin_radius": result["support_margin_radius"],
            "support_area_fraction": result["support_area_fraction"],
            "minimum_gap_radius": float(result["gap"].min()),
            "tail_speed_radius_per_frame": float(result["speed"][-tail:].mean()),
            "maximum_step_angle_degrees": float(result["angle"].max()),
            "point_rmse_m": float(point_rmse),
            "com_rmse_m": float(com_rmse),
            "rotation_error_degrees": float(rotation_mean),
            "oracle_assisted_inference": False,
        }
        (directory / "c1_prediction.json").write_text(json.dumps(record, indent=2) + "\n")
        manifest_records.append(record)

    manifest = {
        "model": "realistic_rigid_diffusion_B4_C1",
        "checkpoint": args.checkpoint,
        "selection_policy": "c1-soft",
        "samples": args.samples,
        "seed": args.seed,
        "objects": len({spec["uid"] for spec in specs}),
        "records": manifest_records,
        "sealed_test_used": True,
        "sealed_test_purpose": "user-authorized public-gallery rendering and post-hoc metrics",
        "oracle_assisted_inference": False,
    }
    manifest_path = output / "gallery_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "manifest": str(manifest_path), "objects": manifest["objects"],
        "records": len(manifest_records),
    }, indent=2))


if __name__ == "__main__":
    main()
