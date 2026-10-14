#!/usr/bin/env python3
"""Export matched ground-truth, physics-consensus and trusted-ranker trajectories."""
from __future__ import annotations

import argparse
import json
import math
import shutil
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
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import enumerate_stable_poses

from .core import decode_boundary_chart, plane_features, signed_plane_minimum
from .evaluate import select_with_support_fallback, support_badness
from .model import initialize_protected_from_floor, sample_boundary_x0
from .ranker import CandidateRanker
from .train import prepare
from .tune_ranker_blend import masked_standardize


DEG = 180 / math.pi


def parse_rows(value: str) -> list[int]:
    rows = [int(item) for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("--rows must be distinct comma-separated indices")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--floor", default="runs/realistic_floor_support_diffusion_v1/R3_shared_plateau_best.pt")
    parser.add_argument("--checkpoint", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--ranker", default="runs/realistic_box_support_diffusion_v1/R5_rotation_ranker.pt")
    parser.add_argument("--manifest", default="data/manifests/rigid_multiboundary_v3.json")
    parser.add_argument("--dataset", default="new_datasets")
    parser.add_argument("--output", required=True)
    parser.add_argument("--rows", type=parse_rows, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--acknowledge-sealed-test", action="store_true")
    parser.add_argument("--box-scale", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--ranker-alpha", type=float, default=0.5)
    parser.add_argument("--ranker-physics-margin", type=float, default=0.05)
    parser.add_argument("--support-score-weight", type=float, default=0.1)
    parser.add_argument("--support-depth-criterion", type=float, default=0.02)
    parser.add_argument("--support-area-criterion", type=float, default=0.05)
    parser.add_argument(
        "--selection-policy", choices=("c1-soft", "c2-support-first"),
        default="c2-support-first",
        help="C1 softly scores support; C2 first restricts selection to support-valid samples.",
    )
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.split == "test" and not args.acknowledge_sealed_test:
        raise ValueError("test rendering requires --acknowledge-sealed-test")

    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    rows = payload[args.split]
    validation = prepare(rows)
    if min(args.rows) < 0 or max(args.rows) >= len(rows):
        raise ValueError(f"row outside [0, {len(rows) - 1}]")
    for row in range(len(validation["token"])):
        if not bool(validation["is_box"][row]):
            continue
        mask = validation["physics_boundary_mask"][row]
        point = validation["physics_boundary_point"][row]
        active_point = point[mask]
        center = 0.5 * (active_point.amin(0) + active_point.amax(0))
        point[mask] = center + args.box_scale * (point[mask] - center)
    validation["plane_features"] = plane_features(validation)

    floor_state = torch.load(args.floor, map_location=device, weights_only=False)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    frames = validation["token"].shape[1]
    model = initialize_protected_from_floor(
        floor_state, validation["condition"].shape[-1] + 5, frames, device, compact=False,
    )
    model.load_state_dict(state["model"])
    model.eval()
    ranker_state = torch.load(args.ranker, map_location="cpu", weights_only=False)
    ranker = CandidateRanker(validation["condition"].shape[-1]).to(device)
    ranker.load_state_dict(ranker_state["model"])
    ranker.eval()
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    selected = {}
    with torch.no_grad():
        for start in range(0, len(validation["token"]), args.eval_batch):
            source_cpu = {
                key: value[start:start + args.eval_batch] for key, value in validation.items()
            }
            source = {key: value.to(device) for key, value in source_cpu.items()}
            size = len(source["token"])
            batch = repeat(source, args.samples)
            base = ((batch["condition"] - state["condition_mean"].to(device))
                    / state["condition_scale"].to(device))
            null_plan = torch.zeros(size * args.samples, 5, device=device)
            null_plan[:, 4] = 1
            proposal = sample_boundary_x0(
                model, abar, torch.cat((base, null_plan), -1), batch["plane_features"],
                batch["physics_boundary_mask"], (size * args.samples, frames, 6), generator,
            )
            proposal_token = (proposal * state["token_scale"].to(device)
                              + state["token_mean"].to(device))
            raw_com, raw_rotation, _ = decode_boundary_chart(
                proposal_token, batch["observed_com"], batch["observed_rotation"],
                batch["radius"], batch["physics_reference"], batch["physics_boundary_point"],
                batch["physics_boundary_normal"], batch["physics_boundary_mask"],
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
                poses = [pose for pose in enumerate_stable_poses(
                    source_cpu["physics_reference"][local].numpy()) if pose["stable"]]
                candidates = torch.tensor(
                    np.stack([-pose["normal"] for pose in poses]), device=device,
                    dtype=raw_rotation.dtype,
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
            onset = torch.full((len(plan),), frames - 1, dtype=torch.long, device=device)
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
                com, rotation, batch["physics_reference"], batch["physics_boundary_point"],
                batch["physics_boundary_normal"], batch["physics_boundary_mask"], batch["radius"],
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
            angle[:, :, 1:] = rotation_geodesic(rotation[:, :, 1:], rotation[:, :, :-1]) * DEG
            predicted_event = rest.any(-1)
            tail = max(1, frames // 4)
            valid_candidate = ~(gap < -1e-5).any(-1) & feasible.all(-1)
            admissible = valid_candidate & predicted_event
            support_valid = (
                admissible
                & (support_margin <= -args.support_depth_criterion)
                & (support_area >= args.support_area_criterion)
            )
            score = (speed[..., -tail:].mean(-1) + angle[..., -tail:].mean(-1) / 180
                     + gap[..., -tail:].clamp_min(0).mean(-1) + angle.amax(-1) / 180
                     + (~valid_candidate).float() * 100)
            score = score + args.support_score_weight * support_badness(
                support_margin, support_area, admissible,
            )
            if args.selection_policy == "c1-soft":
                physics_choice, modes, votes, onset_bin = plurality_fallback_choice(
                    predicted_event, support_face, rest, score, minimum_votes=4,
                )
                allowed = predicted_event.sum(-1) >= 4
                selector_admissible = admissible
            else:
                physics_choice, modes, votes, onset_bin = select_with_support_fallback(
                    support_valid, admissible, support_face, rest, score, minimum_votes=4,
                )
                allowed = admissible.sum(-1) >= 4
                selector_admissible = torch.where(
                    support_valid.any(-1, keepdim=True), support_valid, admissible,
                )
            physics_features = torch.stack((
                speed[..., -tail:].mean(-1), angle[..., -tail:].mean(-1) / 180,
                gap[..., -tail:].clamp_min(0).mean(-1), angle.amax(-1) / 180,
                (~valid_candidate).float(), predicted_event.float(), onset_bin.float() / 3,
            ), -1)
            rank_condition = ((source["condition"] - ranker_state["condition_mean"].to(device))
                              / ranker_state["condition_scale"].to(device))
            learned_energy = ranker(
                rank_condition, source["plane_features"], source["physics_boundary_mask"],
                token.reshape(size, args.samples, frames, 6), physics_features,
            )
            physics_z = masked_standardize(score, selector_admissible)
            baseline_z = physics_z.gather(1, physics_choice[:, None])
            trusted = selector_admissible & (
                physics_z <= baseline_z + args.ranker_physics_margin
            )
            blended = (
                (1 - args.ranker_alpha) * physics_z
                + args.ranker_alpha * masked_standardize(learned_energy, selector_admissible)
            ).masked_fill(~trusted, torch.inf)
            ranker_choice = physics_choice.clone()
            ranker_choice[allowed] = blended.argmin(-1)[allowed]

            for local in range(size):
                row_index = start + local
                if row_index not in args.rows:
                    continue
                selected[row_index] = {
                    "com": com[local].cpu(), "rotation": rotation[local].cpu(),
                    "gap": gap[local].cpu(), "speed": speed[local].cpu(),
                    "angle": angle[local].cpu(), "valid": valid_candidate[local].cpu(),
                    "event": predicted_event[local].cpu(),
                    "support_margin": support_margin[local].cpu(),
                    "support_area": support_area[local].cpu(),
                    "support_valid": support_valid[local].cpu(),
                    "physics_choice": int(physics_choice[local]),
                    "ranker_choice": int(ranker_choice[local]),
                    "selection_mode": modes[local], "votes": int(votes[local]),
                }

    source_pool = dataset(
        args.dataset, load_manifest(args.manifest), args.split, families=("rigid",), seed=42,
        allow_sealed_test=args.split == "test",
    )
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for row_index in args.rows:
        result = selected[row_index]
        cached = rows[row_index]
        matches = [index for index, row in enumerate(source_pool.rows)
                   if row["episode_id"] == cached["scene"]]
        if len(matches) != 1:
            raise RuntimeError(f"expected one source for {cached['scene']}, got {len(matches)}")
        source_index = matches[0]
        source_row = source_pool.rows[source_index]
        sample = source_pool[source_index]
        reference, _, _ = centered_reference(sample["x1"][None], sample["input_mask"][None])
        reference = reference[0]
        prefix = torch.stack((sample["x0"], sample["x1"]))
        active = torch.cat((
            sample["input_mask"][None].expand(2, -1), sample["target_mask"],
        ), 0)
        uid = cached["asset"]
        directory = output / f"row_{row_index:03d}_{uid}_box_{args.box_scale:g}x"
        directory.mkdir(parents=True, exist_ok=True)
        metadata_source = Path(args.dataset) / source_row["source_root"] / source_row["metadata"]
        shutil.copy2(metadata_source, directory / "metadata.json")
        record = {
            "validation_row": row_index, "uid": uid, "scene": cached["scene"],
            "source_rollout": int(source_row["rollout"]), "box_scale": args.box_scale,
            "samples": args.samples, "seed": args.seed, "selection_mode": result["selection_mode"],
            "consensus_votes": result["votes"], "oracle_assisted_inference": False,
            "support_score_weight": args.support_score_weight,
            "support_depth_criterion": args.support_depth_criterion,
            "support_area_criterion": args.support_area_criterion,
            "selection_policy": args.selection_policy,
            "split": args.split, "sealed_test_used": args.split == "test",
            "selectors": {},
        }
        ground_truth = torch.cat((prefix, sample["target"]), 0)[None]
        ground_truth_path = directory / "ground_truth.npz"
        np.savez_compressed(
            ground_truth_path,
            point_positions=ground_truth.numpy().astype(np.float32, copy=False),
            point_active=active[None].numpy(),
            times=np.arange(ground_truth.shape[1], dtype=np.float32) * float(sample["dt"]),
        )
        record["ground_truth"] = str(ground_truth_path)
        for label, choice in (
            ("physics_consensus", result["physics_choice"]),
            ("learned_ranker", result["ranker_choice"]),
        ):
            future = (
                result["com"][choice, :, None]
                + torch.einsum("ni,tij->tnj", reference, result["rotation"][choice])
            )
            trajectory = torch.cat((prefix, future), 0)[None]
            path = directory / f"{label}.npz"
            np.savez_compressed(
                path, point_positions=trajectory.numpy().astype(np.float32, copy=False),
                point_active=active[None].numpy(),
                times=np.arange(trajectory.shape[1], dtype=np.float32) * float(sample["dt"]),
            )
            metrics = {
                "sample_index": choice, "valid_candidate": bool(result["valid"][choice]),
                "predicted_rest_event": bool(result["event"][choice]),
                "support_valid": bool(result["support_valid"][choice]),
                "support_margin_radius": float(result["support_margin"][choice]),
                "support_area_fraction": float(result["support_area"][choice]),
                "minimum_gap_radius": float(result["gap"][choice].min()),
                "tail_speed_radius_per_frame": float(result["speed"][choice, -4:].mean()),
                "maximum_step_angle_degrees": float(result["angle"][choice].max()),
                "trajectory": str(path),
            }
            path.with_suffix(".npz.json").write_text(json.dumps(metrics, indent=2) + "\n")
            record["selectors"][label] = metrics
        summary.append(record)
    summary_path = output / f"box_{args.box_scale:g}x_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"summary": str(summary_path), "records": summary}, indent=2))


if __name__ == "__main__":
    main()
