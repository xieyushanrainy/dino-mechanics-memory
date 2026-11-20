#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.evaluate_support_chart import (
    kinematic_rest_mask,
    plurality_fallback_choice,
)
from experiments.kubric_clearance_diffusion_v1.train import repeat
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import enumerate_stable_poses

from .core import decode_boundary_chart, plane_features, signed_plane_minimum
from .model import initialize_from_floor, initialize_protected_from_floor, sample_boundary_x0
from .ranker import CandidateRanker
from .train import normalized_condition, prepare
from .tune_ranker_blend import masked_standardize


DEG = 180 / math.pi


def accumulator():
    return defaultdict(float, episodes=0.0)


def masked_percentile_quality(value, mask):
    """Candidate-relative percentile in [0, 1], where larger is better."""
    left = value[:, :, None]
    right = value[:, None, :]
    valid_right = mask[:, None, :]
    below = ((right < left) & valid_right).sum(-1).to(value.dtype)
    tied = ((right == left) & valid_right).sum(-1).to(value.dtype)
    count = mask.sum(-1, keepdim=True).to(value.dtype)
    quality = (below + 0.5 * tied - 0.5) / (count - 1).clamp_min(1)
    quality = quality.clamp(0, 1)
    return torch.where(mask, quality, torch.zeros_like(quality))


def support_badness(support_margin, support_area, admissible):
    """Bounded support preference: COM depth first, face area second."""
    depth_quality = masked_percentile_quality(-support_margin, admissible)
    area_quality = masked_percentile_quality(support_area, admissible)
    return 0.7 * (1 - depth_quality) + 0.3 * (1 - area_quality)


def select_with_support_fallback(
    support_valid, physics_valid, support_face, rest, score, minimum_votes=4,
):
    """Prefer support-valid samples; fall back only to old-valid samples.

    This makes the compatibility path explicit.  An episode with no candidate
    meeting the new polygon criterion is not discarded when it still has a
    nonpenetrating, feasible, persistent-rest candidate under the old policy.
    """
    chosen, modes, votes, onset_bin = plurality_fallback_choice(
        support_valid, support_face, rest, score, minimum_votes=minimum_votes,
    )
    has_support = support_valid.any(-1)
    has_physics = physics_valid.any(-1)
    for row in range(len(chosen)):
        if bool(has_support[row]):
            modes[row] = "support_approved" if modes[row] == "approved" else "support_plurality"
            continue
        if bool(has_physics[row]):
            candidate_score = score[row].masked_fill(~physics_valid[row], torch.inf)
            chosen[row] = candidate_score.argmin()
            modes[row] = "small_support_fallback"
            votes[row] = int(physics_valid[row].sum())
        else:
            modes[row] = "invalid_fallback"
    return chosen, modes, votes, onset_bin


def add_metrics(total, per_rotation, com, rotation, gap, feasible, speed, angle,
                rest_speed, source, chosen, allowed, support_margin, support_area,
                physics_valid, support_valid):
    batch = torch.arange(len(chosen), device=chosen.device)
    selected_gap = gap[batch, chosen]
    contact = source["physics_contact"] & source["valid"]
    floating = ((selected_gap > 0.02) & contact).sum(-1) / contact.sum(-1).clamp_min(1)
    invalid = ((selected_gap < -1e-5).any(-1) | ~feasible[batch, chosen].all(-1))
    com_error = torch.linalg.vector_norm(com[batch, chosen] - source["com"], dim=-1)
    com_rmse = torch.sqrt(
        (com_error.square() * source["valid"]).sum(-1) / source["valid"].sum(-1).clamp_min(1)
    )
    truth_step = rotation_geodesic(source["rotation"][:, 1:], source["rotation"][:, :-1]) * DEG
    spike = angle[batch, chosen].amax(-1) / truth_step.amax(-1).clamp_min(1e-3) > 3
    rest = source["physics_rest"] & source["valid"]
    selected_rest = (speed[batch, chosen] * rest).sum(-1) / rest.sum(-1).clamp_min(1)
    values = {
        "best_rotation": per_rotation.min(-1).values,
        "first_rotation": per_rotation[:, 0],
        "selected_rotation": per_rotation[batch, chosen],
        "selected_com_rmse": com_rmse,
        "selected_invalid": invalid.float(),
        "selected_floating": floating,
        "selected_rest_speed": selected_rest,
        "selected_spike": spike.float(),
        "selected_terminal_gap": selected_gap[:, -1],
        "consensus_approved": allowed.float(),
        "selected_support_margin": support_margin[batch, chosen],
        "selected_support_area": support_area[batch, chosen],
        "selected_weak_support": (
            (support_margin[batch, chosen] > -0.02)
            | (support_area[batch, chosen] < 0.05)
        ).float(),
        "candidate_physics_valid_coverage": physics_valid.any(-1).float(),
        "candidate_support_valid_coverage": support_valid.any(-1).float(),
        "candidate_support_consensus_coverage": (support_valid.sum(-1) >= 4).float(),
        "selected_physics_valid": physics_valid[batch, chosen].float(),
        "selected_support_valid": support_valid[batch, chosen].float(),
    }
    total["episodes"] += len(chosen)
    for key, value in values.items(): total[key] += float(value.sum())


def finalize(total):
    count = total.pop("episodes")
    if not count:
        return {"episodes": 0}
    return {"episodes": int(count), **{key: value / count for key, value in total.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/diffusion_rigid_trace_v1/realistic_physics_cache.pt")
    parser.add_argument("--floor", default="runs/realistic_floor_support_diffusion_v1/R3_shared_plateau_best.pt")
    parser.add_argument("--checkpoint", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--output", default="runs/realistic_box_support_diffusion_v1/C1_support_score_eval.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--acknowledge-sealed-test", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-bank", default="")
    parser.add_argument("--box-scale", type=float, default=1.0)
    parser.add_argument("--wall-only", action="store_true")
    parser.add_argument("--ranker", default="")
    parser.add_argument("--ranker-alpha", type=float, default=0.5)
    parser.add_argument("--ranker-physics-margin", type=float, default=float("inf"))
    parser.add_argument("--minimum-support-depth", type=float, default=0.0,
                        help="require COM to lie this many radii inside the support polygon")
    parser.add_argument("--minimum-support-area", type=float, default=0.0,
                        help="minimum support-face area as a fraction of the largest face")
    parser.add_argument("--support-score-weight", type=float, default=0.1,
                        help="soft support badness weight; set 0 to reproduce the old selector")
    parser.add_argument("--support-depth-criterion", type=float, default=0.02)
    parser.add_argument("--support-area-criterion", type=float, default=0.05)
    parser.add_argument(
        "--selection-policy", choices=("c1-soft", "c2-support-first"),
        default="c1-soft",
        help="C1 softly scores support; C2 first restricts selection to support-valid samples.",
    )
    args = parser.parse_args(); device = torch.device(args.device)
    if args.split == "test" and not args.acknowledge_sealed_test:
        raise ValueError("test evaluation requires --acknowledge-sealed-test")
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    rows = payload[args.split]
    if args.limit: rows = rows[:args.limit]
    validation = prepare(rows)
    if args.box_scale != 1.0 or args.wall_only:
        for row in range(len(validation["token"])):
            if not bool(validation["is_box"][row]):
                continue
            mask = validation["physics_boundary_mask"][row]
            point = validation["physics_boundary_point"][row]
            normal = validation["physics_boundary_normal"][row]
            if args.box_scale != 1.0:
                active_point = point[mask]
                center = 0.5 * (active_point.amin(0) + active_point.amax(0))
                point[mask] = center + args.box_scale * (point[mask] - center)
            if args.wall_only:
                # The realistic corpus is Z-up; retain its floor and the nearest
                # non-floor plane to form a counterfactual floor-plus-wall scene.
                floor = mask & (normal[:, 2] > 0.9)
                wall_candidates = (mask & ~floor).nonzero().flatten()
                keep = floor.clone()
                if len(wall_candidates):
                    gap = (((validation["observed_com"][row] - point[wall_candidates])
                            * normal[wall_candidates]).sum(-1))
                    keep[wall_candidates[gap.argmin()]] = True
                validation["physics_boundary_mask"][row] = keep
        validation["plane_features"] = plane_features(validation)
    floor_state = torch.load(args.floor, map_location=device, weights_only=False)
    frames = validation["token"].shape[1]
    selected_state = floor_state
    if args.checkpoint:
        selected_state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    architecture = selected_state.get("architecture")
    if architecture in {"protected_boundary_residual_v1", "protected_boundary_residual_v2"}:
        model = initialize_protected_from_floor(
            floor_state, validation["condition"].shape[-1] + 5, frames, device,
            compact=architecture == "protected_boundary_residual_v1",
        )
    else:
        model = initialize_from_floor(
            floor_state, validation["condition"].shape[-1] + 5, frames, device,
        )
    if args.checkpoint:
        model.load_state_dict(selected_state["model"])
    model.eval(); _, abar = cosine_schedule(30, device)
    ranker = ranker_state = None
    if args.ranker:
        ranker_state = torch.load(args.ranker, map_location="cpu", weights_only=False)
        ranker = CandidateRanker(validation["condition"].shape[-1]).to(device)
        ranker.load_state_dict(ranker_state["model"]); ranker.eval()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    panels = {name: accumulator() for name in ("all", "floor", "box", "box_single", "box_multi")}
    fallback = defaultdict(int); records = []
    bank = defaultdict(list)
    with torch.no_grad():
        for start in range(0, len(validation["token"]), args.eval_batch):
            source_cpu = {key: value[start:start + args.eval_batch] for key, value in validation.items()}
            source = {key: value.to(device) for key, value in source_cpu.items()}
            size = len(source["token"]); batch = repeat(source, args.samples)
            base = ((batch["condition"] - selected_state["condition_mean"].to(device))
                    / selected_state["condition_scale"].to(device))
            null_plan = torch.zeros(size * args.samples, 5, device=device); null_plan[:, 4] = 1
            proposal = sample_boundary_x0(
                model, abar, torch.cat((base, null_plan), -1), batch["plane_features"],
                batch["physics_boundary_mask"], (size * args.samples, frames, 6), generator,
            )
            proposal_token = (proposal * selected_state["token_scale"].to(device)
                              + selected_state["token_mean"].to(device))
            raw_com, raw_rotation, _ = decode_boundary_chart(
                proposal_token, batch["observed_com"], batch["observed_rotation"],
                batch["radius"], batch["physics_reference"], batch["physics_boundary_point"],
                batch["physics_boundary_normal"], batch["physics_boundary_mask"],
            )
            raw_gap = signed_plane_minimum(
                raw_com, raw_rotation, batch["physics_reference"], batch["physics_boundary_point"],
                batch["physics_boundary_normal"], batch["physics_boundary_mask"], batch["radius"],
            ).amin(-1)
            raw_rotation_group = raw_rotation.reshape(size, args.samples, frames, 3, 3)
            support_up = torch.zeros(size, args.samples, 3, device=device)
            support_face = torch.full((size, args.samples), -1, dtype=torch.long, device=device)
            support_margin = torch.zeros(size, args.samples, device=device)
            support_area = torch.zeros(size, args.samples, device=device)
            for local in range(size):
                poses = [pose for pose in enumerate_stable_poses(
                    source_cpu["physics_reference"][local].numpy()) if pose["stable"]]
                candidates = torch.tensor(
                    np.stack([-pose["normal"] for pose in poses]), device=device,
                    dtype=raw_rotation.dtype,
                )
                face = (raw_rotation_group[local, :, -1, :, 2] @ candidates.T).argmax(-1)
                support_face[local] = face; support_up[local] = candidates[face]
                margins = torch.tensor(
                    [pose["margin"] for pose in poses], device=device, dtype=raw_rotation.dtype,
                )
                areas = torch.tensor(
                    [pose["area"] for pose in poses], device=device, dtype=raw_rotation.dtype,
                )
                support_margin[local] = margins[face]
                support_area[local] = areas[face]
            rest = kinematic_rest_mask(
                raw_com, raw_rotation, raw_gap, batch["observed_com"],
                batch["observed_rotation"], batch["radius"], 0.05, 10.0, 2,
            )
            plan = torch.zeros(size * args.samples, 5, device=device)
            plan[:, :3] = support_up.reshape(-1, 3); plan[:, 3] = rest.any(-1).float()
            onset = torch.full((len(plan),), frames - 1, device=device, dtype=torch.long)
            event = rest.any(-1); onset[event] = rest[event].long().argmax(-1)
            plan[:, 4] = onset.float() / max(frames - 1, 1)
            clean = sample_boundary_x0(
                model, abar, torch.cat((base, plan), -1), batch["plane_features"],
                batch["physics_boundary_mask"], (size * args.samples, frames, 6), generator,
            )
            token = clean * selected_state["token_scale"].to(device) + selected_state["token_mean"].to(device)
            raw_com, raw_rotation, _ = decode_boundary_chart(
                token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
                batch["physics_reference"], batch["physics_boundary_point"],
                batch["physics_boundary_normal"], batch["physics_boundary_mask"],
            )
            raw_gap = signed_plane_minimum(
                raw_com, raw_rotation, batch["physics_reference"], batch["physics_boundary_point"],
                batch["physics_boundary_normal"], batch["physics_boundary_mask"], batch["radius"],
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
            error = rotation_geodesic(rotation, source["rotation"][:, None]) * DEG
            per_rotation = (error * source["valid"][:, None]).sum(-1) / source["valid"].sum(-1)[:, None]
            previous = torch.cat((
                source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
                com[:, :, :-1],
            ), 2)
            speed = torch.linalg.vector_norm(com - previous, dim=-1) / source["radius"][:, None, None]
            angle = torch.zeros_like(speed)
            angle[:, :, 0] = rotation_geodesic(source["observed_rotation"][:, None], rotation[:, :, 0]) * DEG
            angle[:, :, 1:] = rotation_geodesic(rotation[:, :, 1:], rotation[:, :, :-1]) * DEG
            rest_group = rest.reshape(size, args.samples, frames)
            predicted_event = rest_group.any(-1)
            tail = max(1, frames // 4)
            valid_candidate = ~(gap < -1e-5).any(-1) & feasible.all(-1)
            physics_valid = valid_candidate & predicted_event
            support_valid = (
                physics_valid
                & (support_margin <= -args.support_depth_criterion)
                & (support_area >= args.support_area_criterion)
            )
            score = (speed[..., -tail:].mean(-1) + angle[..., -tail:].mean(-1) / 180
                     + gap[..., -tail:].clamp_min(0).mean(-1) + angle.amax(-1) / 180
                     + (~valid_candidate).float() * 100)
            score = score + args.support_score_weight * support_badness(
                support_margin, support_area, physics_valid,
            )
            support_qualified = predicted_event
            if args.minimum_support_depth > 0:
                support_qualified = support_qualified & (
                    support_margin <= -args.minimum_support_depth
                )
            if args.minimum_support_area > 0:
                support_qualified = support_qualified & (
                    support_area >= args.minimum_support_area
                )
            if args.selection_policy == "c1-soft":
                # Winning policy: support quality changes the score but does
                # not remove an otherwise physics-valid hypothesis.
                chosen, modes, cluster_votes, onset_bin = plurality_fallback_choice(
                    support_qualified, support_face, rest_group, score, minimum_votes=4,
                )
                allowed = support_qualified.sum(-1) >= 4
                selector_admissible = physics_valid
            else:
                # C2 ablation: support-valid hypotheses form the primary pool;
                # fall back explicitly when the generator supplies none.
                primary_support = support_valid & support_qualified
                chosen, modes, cluster_votes, onset_bin = select_with_support_fallback(
                    primary_support, physics_valid, support_face, rest_group, score,
                    minimum_votes=4,
                )
                allowed = physics_valid.sum(-1) >= 4
                selector_admissible = torch.where(
                    support_valid.any(-1, keepdim=True), support_valid, physics_valid,
                )
            physics = torch.stack((
                speed[..., -tail:].mean(-1), angle[..., -tail:].mean(-1) / 180,
                gap[..., -tail:].clamp_min(0).mean(-1), angle.amax(-1) / 180,
                (~valid_candidate).float(), predicted_event.float(), onset_bin.float() / 3,
            ), -1)
            if ranker is not None:
                condition = ((source["condition"] - ranker_state["condition_mean"].to(device))
                             / ranker_state["condition_scale"].to(device))
                learned_energy = ranker(
                    condition, source["plane_features"], source["physics_boundary_mask"],
                    token.reshape(size, args.samples, frames, 6), physics,
                )
                admissible = valid_candidate & predicted_event
                if args.selection_policy == "c1-soft":
                    selector_admissible = admissible
                physics_z = masked_standardize(score, selector_admissible)
                baseline_z = physics_z.gather(1, chosen[:, None])
                trusted = selector_admissible & (
                    physics_z <= baseline_z + args.ranker_physics_margin
                )
                blended = (
                    (1 - args.ranker_alpha) * physics_z
                    + args.ranker_alpha * masked_standardize(learned_energy, selector_admissible)
                ).masked_fill(~trusted, torch.inf)
                rank_choice = blended.argmin(-1)
                chosen[allowed] = rank_choice[allowed]
            for mode in modes: fallback[mode] += 1
            target_gap = signed_plane_minimum(
                source["com"], source["rotation"], source["physics_reference"],
                source["physics_boundary_point"], source["physics_boundary_normal"],
                source["physics_boundary_mask"], source["radius"],
            )
            target_active = ((target_gap <= 0.02) & source["valid"][..., None]).sum(-1)
            if args.save_bank:
                com_error_all = torch.linalg.vector_norm(com - source["com"][:, None], dim=-1)
                com_rmse_all = torch.sqrt(
                    (com_error_all.square() * source["valid"][:, None]).sum(-1)
                    / source["valid"].sum(-1)[:, None].clamp_min(1)
                )
                for key, value in {
                    "condition": source["condition"], "plane_features": source["plane_features"],
                    "plane_mask": source["physics_boundary_mask"],
                    "candidate_token": token.reshape(size, args.samples, frames, 6),
                    "physics_features": physics, "rotation_error": per_rotation,
                    "com_rmse": com_rmse_all,
                    "valid_candidate": valid_candidate,
                    "is_box": source["is_box"],
                }.items(): bank[key].append(value.detach().cpu())
            masks = {
                "all": torch.ones(size, dtype=torch.bool, device=device),
                "floor": ~source["is_box"], "box": source["is_box"],
                "box_single": source["is_box"] & ~(target_active >= 2).any(-1),
                "box_multi": source["is_box"] & (target_active >= 2).any(-1),
            }
            for name, mask in masks.items():
                if not mask.any(): continue
                subset = {key: value[mask] for key, value in source.items()}
                add_metrics(
                    panels[name], per_rotation[mask], com[mask], rotation[mask], gap[mask],
                    feasible[mask], speed[mask], angle[mask], None, subset,
                    chosen[mask], allowed[mask], support_margin[mask], support_area[mask],
                    physics_valid[mask], support_valid[mask],
                )
            for local in range(size):
                selected_index = int(chosen[local])
                records.append({
                    "validation_row": start + local, "scene": rows[start + local]["scene"],
                    "environment": "box" if bool(source["is_box"][local]) else "floor",
                    "chosen_sample": selected_index, "selection_mode": modes[local],
                    "rest_votes": int(predicted_event[local].sum()),
                    "cluster_votes": int(cluster_votes[local]),
                    "selected_physics_valid": bool(physics_valid[local, selected_index]),
                    "selected_support_valid": bool(support_valid[local, selected_index]),
                    "selected_support_margin": float(support_margin[local, selected_index]),
                    "selected_support_area": float(support_area[local, selected_index]),
                })
    result = {
        "experiment": "boundary_native_deployable_evaluation",
        "checkpoint": args.checkpoint or "zero-connected floor initialization",
        "split": args.split, "limit": args.limit,
        "samples": args.samples, "seed": args.seed, "oracle_assisted_inference": False,
        "counterfactual_boundary": {
            "box_scale": args.box_scale, "wall_only": args.wall_only,
        },
        "ranker": args.ranker or None, "ranker_alpha": args.ranker_alpha if args.ranker else None,
        "ranker_physics_margin": (
            args.ranker_physics_margin if args.ranker and math.isfinite(args.ranker_physics_margin)
            else None
        ),
        "minimum_support_depth": args.minimum_support_depth,
        "minimum_support_area": args.minimum_support_area,
        "support_score_weight": args.support_score_weight,
        "support_depth_criterion": args.support_depth_criterion,
        "support_area_criterion": args.support_area_criterion,
        "selection_policy": args.selection_policy,
        "sealed_test_used": args.split == "test", "fallback_counts": dict(fallback),
        "panels": {name: finalize(total) for name, total in panels.items()},
        "records": records,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    if args.save_bank:
        bank_payload = {key: torch.cat(value) for key, value in bank.items()}
        bank_payload.update({
            "checkpoint": args.checkpoint, "split": args.split, "samples": args.samples,
            "seed": args.seed, "sealed_test_used": args.split == "test",
            "box_scale": args.box_scale, "wall_only": args.wall_only,
        })
        bank_path = Path(args.save_bank); bank_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bank_payload, bank_path)
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
