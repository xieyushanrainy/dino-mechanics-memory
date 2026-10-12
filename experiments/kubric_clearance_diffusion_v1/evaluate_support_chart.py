#!/usr/bin/env python3
"""S2 oracle gate: decode K5b in stable support-relative rest coordinates."""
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
from experiments.rotation_rigid_prior_twopass_v1.probes.stable_poses import enumerate_stable_poses

from .audit_support import support_rows
from .core import decode, make_targets, sample_x0
from .support_core import decode_support_chart
from .train import repeat
from .train_support_conditioned import add_support_labels, initialize_conditioned


def kinematic_rest_mask(com, rotation, clearance, observed_com, observed_rotation,
                        radius, speed_threshold, angular_threshold, minimum_frames):
    previous_com = torch.cat((observed_com[:, None], com[:, :-1]), 1)
    speed = torch.linalg.vector_norm(com - previous_com, dim=-1) / radius[:, None]
    previous_rotation = torch.cat((observed_rotation[:, None], rotation[:, :-1]), 1)
    angle = rotation_geodesic(previous_rotation, rotation) * 180 / math.pi
    candidate = ((clearance <= 0.02) & (speed <= speed_threshold)
                 & (angle <= angular_threshold))
    mask = torch.zeros_like(candidate)
    for row in range(len(candidate)):
        if bool(candidate[row, -minimum_frames:].all()):
            onset = candidate.shape[1] - minimum_frames
            while onset and bool(candidate[row, onset - 1]):
                onset -= 1
            mask[row, onset:] = True
    return mask


def plurality_fallback_choice(predicted_event, support_face_index, rest_mask, score,
                              minimum_votes, onset_bins=4):
    """Select approved consensus, plurality contact, or lowest-score fallback.

    Approved episodes retain the established selector.  Rejected episodes with
    one or more rest proposals vote on (stable face, rest-onset bin); ties are
    resolved by the best physics score within each tied cluster.  Zero-rest
    episodes use the globally lowest physics score rather than sample zero.
    """
    batch, samples = predicted_event.shape
    frames = rest_mask.shape[-1]
    rest = rest_mask.reshape(batch, samples, frames)
    onset = torch.full((batch, samples), frames, dtype=torch.long, device=score.device)
    active = predicted_event
    onset[active] = rest[active].to(torch.int64).argmax(-1)
    onset_bin = (onset * onset_bins // max(frames, 1)).clamp_max(onset_bins - 1)
    hypothesis = support_face_index * onset_bins + onset_bin
    chosen = torch.zeros(batch, dtype=torch.long, device=score.device)
    modes, cluster_votes = [], []
    for row in range(batch):
        active_indices = active[row].nonzero().flatten()
        if len(active_indices) >= minimum_votes:
            chosen[row] = active_indices[score[row, active_indices].argmin()]
            modes.append("approved"); cluster_votes.append(int(len(active_indices)))
        elif len(active_indices):
            keys = hypothesis[row, active_indices]
            unique, counts = keys.unique(return_counts=True)
            largest = int(counts.max())
            tied = unique[counts == largest]
            best_index, best_score = None, None
            for key in tied:
                members = active_indices[keys == key]
                candidate = members[score[row, members].argmin()]
                value = float(score[row, candidate])
                if best_score is None or value < best_score:
                    best_index, best_score = candidate, value
            chosen[row] = best_index
            modes.append("plurality"); cluster_votes.append(largest)
        else:
            chosen[row] = score[row].argmin()
            modes.append("zero_rest"); cluster_votes.append(0)
    return chosen, modes, cluster_votes, onset_bin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="runs/net_wrench_diffusion_v1/kubric_physics_cache.pt")
    parser.add_argument("--base", default="runs/diffusion_rigid_trace_v1/kubric_se3_full_rngfixed.pt")
    parser.add_argument("--motion", default="runs/kubric_clearance_diffusion_v1/K2_clearance_3000_step2500.pt")
    parser.add_argument("--output", default="runs/kubric_support_diffusion_v1/S2_oracle_support_chart.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--face-mode", choices=("oracle", "nearest"), default="oracle")
    parser.add_argument("--conditioned-checkpoint", default="")
    parser.add_argument("--shared-checkpoint", default="",
                        help="one denoiser used for null-plan proposal and conditioned generation")
    parser.add_argument("--onset-mode", choices=("oracle", "kinematic"), default="oracle")
    parser.add_argument("--speed-threshold", type=float, default=0.02)
    parser.add_argument("--angular-threshold", type=float, default=2.0)
    parser.add_argument("--minimum-rest-frames", type=int, default=3)
    parser.add_argument("--selector-min-votes", type=int, default=0)
    parser.add_argument("--selector-spike-weight", type=float, default=0.0)
    parser.add_argument("--rejected-fallback", choices=("sample0", "plurality"), default="sample0")
    args = parser.parse_args(); device = torch.device(args.device)
    if args.rejected_fallback == "plurality" and args.face_mode != "nearest":
        raise ValueError("plurality fallback requires deployable nearest-face inference")
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    validation = add_support_labels(make_targets(stack(payload["validation"], True)))
    frames = validation["token"].shape[1]
    base = base_state = motion = motion_state = None
    shared = shared_state = None
    if args.shared_checkpoint:
        shared_state = torch.load(args.shared_checkpoint, map_location=device, weights_only=False)
        shared = TemporalDenoiser(6, validation["condition"].shape[-1] + 5, frames).to(device)
        shared.load_state_dict(shared_state["model"]); shared.eval()
    else:
        base_state = torch.load(args.base, map_location=device, weights_only=False)
        base = TemporalDenoiser(6, validation["condition"].shape[-1], frames).to(device)
        base.load_state_dict(base_state["model"]); base.eval()
        motion_state = torch.load(args.motion, map_location=device, weights_only=False)
        motion = TemporalDenoiser(6, validation["condition"].shape[-1], frames).to(device)
        motion.load_state_dict(motion_state["model"]); motion.eval()
    conditioned = conditioned_state = None
    if args.shared_checkpoint:
        conditioned, conditioned_state = shared, shared_state
    elif args.conditioned_checkpoint:
        conditioned_state = torch.load(args.conditioned_checkpoint, map_location=device, weights_only=False)
        conditioned = initialize_conditioned(
            motion_state, validation["condition"].shape[-1], frames, device,
        )
        conditioned.load_state_dict(conditioned_state["model"]); conditioned.eval()
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    totals = {key: 0.0 for key in (
        "best_rotation", "committed_rotation", "com_rmse", "invalid", "floating",
        "rest_speed", "rest_angular", "joint_sample", "spike",
        "predicted_rest", "rest_event_recall", "rest_event_false_positive",
        "selected_rotation", "selected_floating", "selected_rest_speed", "selected_spike",
    )}; count = 0; consensus_accepted = 0; support_records = []
    fallback_counts = {"approved": 0, "plurality": 0, "zero_rest": 0}
    rejected_metrics = {
        name: {key: 0.0 for key in ("rotation", "floating", "rest_speed", "spike")}
        for name in ("sample0", "fallback")
    }
    plurality_records = []
    selected_support_terminal = []
    with torch.no_grad():
        for start in range(0, len(validation["token"]), args.eval_batch):
            source_cpu = {key: value[start:start + args.eval_batch] for key, value in validation.items()}
            source = {key: value.to(device) for key, value in source_cpu.items()}
            size = len(source["token"]); batch = repeat(source, args.samples)
            if shared is not None:
                conditioning_base = (
                    (batch["condition"] - shared_state["condition_mean"].to(device))
                    / shared_state["condition_scale"].to(device)
                )
                null_plan = torch.zeros(size * args.samples, 5, device=device)
                null_plan[:, 4] = 1.0
                proposal_clean = sample_x0(
                    shared, abar, torch.cat((conditioning_base, null_plan), -1),
                    (size * args.samples, frames, 6), generator,
                )
                token = (proposal_clean * shared_state["token_scale"].to(device)
                         + shared_state["token_mean"].to(device))
            else:
                condition = ((batch["condition"] - base_state["condition_mean"].to(device))
                             / base_state["condition_scale"].to(device))
                base_clean = sample_ddpm(base, condition, (size * args.samples, frames, 6), 30, generator)
                base_token = (base_clean * base_state["token_scale"].to(device)
                              + base_state["token_mean"].to(device) + batch["prior_token"])
                conditioning_base = (
                    (batch["condition"] - motion_state["condition_mean"].to(device))
                    / motion_state["condition_scale"].to(device)
                )
                motion_clean = sample_x0(motion, abar, conditioning_base,
                                         (size * args.samples, frames, 6), generator)
                motion_token = (motion_clean * motion_state["token_scale"].to(device)
                                + motion_state["token_mean"].to(device))
                token = torch.cat((base_token[..., 3:6], motion_token[..., 3:6]), -1)
            support_up = batch["support_condition"][..., :3]
            raw_com, raw_rotation, raw_clearance = decode(
                token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
                batch["physics_reference"], batch["physics_boundary_point"],
                batch["physics_boundary_normal"],
            )
            if args.face_mode == "nearest":
                raw_rotation = raw_rotation.reshape(size, args.samples, frames, 3, 3)
                selected = torch.zeros(size, args.samples, 3, device=device)
                support_face_index = torch.full(
                    (size, args.samples), -1, device=device, dtype=torch.long,
                )
                for local in range(size):
                    poses = [item for item in enumerate_stable_poses(
                        source_cpu["physics_reference"][local].numpy()) if item["stable"]]
                    if not poses:
                        continue
                    candidates = torch.tensor(
                        np.stack([-item["normal"] for item in poses]),
                        device=device, dtype=raw_rotation.dtype,
                    )
                    raw_up = raw_rotation[local, :, -1, :, 2]
                    face = (raw_up @ candidates.T).argmax(-1)
                    support_face_index[local] = face
                    selected[local] = candidates[face]
                support_up = selected.reshape(size * args.samples, 3)
                raw_rotation = raw_rotation.reshape(size * args.samples, frames, 3, 3)
            rest_mask = batch["physics_rest"]
            if args.onset_mode == "kinematic":
                rest_mask = kinematic_rest_mask(
                    raw_com, raw_rotation, raw_clearance, batch["observed_com"],
                    batch["observed_rotation"], batch["radius"], args.speed_threshold,
                    args.angular_threshold, args.minimum_rest_frames,
                )
            if conditioned is not None:
                plan = batch["support_condition"].clone()
                plan[..., :3] = support_up
                if args.onset_mode == "kinematic":
                    plan[..., 3] = rest_mask.any(-1).to(plan.dtype)
                    onset = torch.full((len(plan),), frames - 1, device=device, dtype=torch.long)
                    active = rest_mask.any(-1)
                    onset[active] = rest_mask[active].to(torch.int64).argmax(-1)
                    plan[..., 4] = onset.to(plan.dtype) / max(frames - 1, 1)
                augmented = torch.cat((conditioning_base, plan), -1)
                conditioned_clean = sample_x0(
                    conditioned, abar, augmented,
                    (size * args.samples, frames, 6), generator,
                )
                token = (conditioned_clean * conditioned_state["token_scale"].to(device)
                         + conditioned_state["token_mean"].to(device))
                if args.onset_mode == "kinematic":
                    raw_com, raw_rotation, raw_clearance = decode(
                        token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
                        batch["physics_reference"], batch["physics_boundary_point"],
                        batch["physics_boundary_normal"],
                    )
                    rest_mask = kinematic_rest_mask(
                        raw_com, raw_rotation, raw_clearance, batch["observed_com"],
                        batch["observed_rotation"], batch["radius"], args.speed_threshold,
                        args.angular_threshold, args.minimum_rest_frames,
                    )
            com, rotation, clearance = decode_support_chart(
                token, batch["observed_com"], batch["observed_rotation"], batch["radius"],
                batch["physics_reference"], batch["physics_boundary_point"], batch["physics_boundary_normal"],
                support_up, rest_mask,
            )
            com = com.reshape(size, args.samples, frames, 3)
            rotation = rotation.reshape(size, args.samples, frames, 3, 3)
            clearance = clearance.reshape(size, args.samples, frames)
            valid = source["valid"][:, None]
            error = rotation_geodesic(rotation, source["rotation"][:, None]) * 180 / math.pi
            per = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
            totals["best_rotation"] += float(per.min(1).values.sum())
            totals["committed_rotation"] += float(per[:, 0].sum())
            com_error = torch.linalg.vector_norm(com[:, 0] - source["com"], dim=-1)
            totals["com_rmse"] += float(torch.sqrt(
                (com_error.square() * source["valid"]).sum(-1) / source["valid"].sum(-1).clamp_min(1)
            ).sum())
            invalid = (clearance < -1e-6).any(-1)
            totals["invalid"] += float(invalid.float().mean(1).sum())
            contact = source["physics_contact"][:, None] & valid
            floating = ((clearance > 0.02) & contact).sum(-1) / contact.sum(-1).clamp_min(1)
            totals["floating"] += float(floating.mean(1).sum())
            previous = torch.cat((source["observed_com"][:, None, None].expand(-1, args.samples, -1, -1),
                                  com[:, :, :-1]), 2)
            speed = torch.linalg.vector_norm(com - previous, dim=-1) / source["radius"][:, None, None]
            angle = torch.zeros_like(speed)
            angle[:, :, 0] = rotation_geodesic(source["observed_rotation"][:, None], rotation[:, :, 0]) * 180 / math.pi
            angle[:, :, 1:] = rotation_geodesic(rotation[:, :, 1:], rotation[:, :, :-1]) * 180 / math.pi
            rest = source["physics_rest"][:, None] & valid
            rest_speed = (speed * rest).sum(-1) / rest.sum(-1).clamp_min(1)
            rest_angular = (angle * rest).sum(-1) / rest.sum(-1).clamp_min(1)
            totals["rest_speed"] += float(rest_speed.mean(1).sum())
            totals["rest_angular"] += float(rest_angular.mean(1).sum())
            totals["joint_sample"] += float(((floating <= 0.1) & (rest_speed <= 0.02)).any(1).sum())
            truth_step = rotation_geodesic(source["rotation"][:, 1:], source["rotation"][:, :-1]) * 180 / math.pi
            totals["spike"] += float((angle[:, 0].amax(-1) / truth_step.amax(-1).clamp_min(1e-3) > 3).sum())
            predicted_event = rest_mask.reshape(size, args.samples, frames).any(-1)
            truth_event = source["support_episode"][:, None]
            totals["predicted_rest"] += float(predicted_event.float().mean(1).sum())
            totals["rest_event_recall"] += float((predicted_event & truth_event).float().mean(1).sum())
            totals["rest_event_false_positive"] += float((predicted_event & ~truth_event).float().mean(1).sum())
            chosen = torch.zeros(size, dtype=torch.long, device=device)
            allowed = torch.ones(size, dtype=torch.bool, device=device)
            if args.selector_min_votes:
                tail = max(1, frames // 4)
                score = (speed[..., -tail:].mean(-1) + angle[..., -tail:].mean(-1) / 180
                         + clearance[..., -tail:].mean(-1)
                         + args.selector_spike_weight * angle.amax(-1) / 180)
                allowed = predicted_event.sum(1) >= args.selector_min_votes
                event_score = score.masked_fill(~predicted_event, torch.inf)
                chosen[allowed] = event_score[allowed].argmin(-1)
                if args.rejected_fallback == "plurality":
                    chosen, modes, cluster_votes, onset_bin = plurality_fallback_choice(
                        predicted_event, support_face_index,
                        rest_mask.reshape(size, args.samples, frames), score,
                        args.selector_min_votes,
                    )
                    for local, mode in enumerate(modes):
                        fallback_counts[mode] += 1
                        if mode == "plurality":
                            plurality_records.append({
                                "validation_row": start + local,
                                "chosen_sample": int(chosen[local]),
                                "rest_votes": int(predicted_event[local].sum()),
                                "cluster_votes": cluster_votes[local],
                                "support_face_index": int(support_face_index[local, chosen[local]]),
                                "onset_bin": int(onset_bin[local, chosen[local]]),
                                "physics_score": float(score[local, chosen[local]]),
                            })
                else:
                    fallback_counts["approved"] += int(allowed.sum())
                    fallback_counts["plurality"] += int(
                        ((predicted_event.sum(1) > 0) & ~allowed).sum()
                    )
                    fallback_counts["zero_rest"] += int((predicted_event.sum(1) == 0).sum())
            consensus_accepted += int(allowed.sum())
            batch_index = torch.arange(size, device=device)
            totals["selected_rotation"] += float(per[batch_index, chosen].sum())
            totals["selected_floating"] += float(floating[batch_index, chosen].sum())
            totals["selected_rest_speed"] += float(rest_speed[batch_index, chosen].sum())
            selected_angle = angle[batch_index, chosen].amax(-1)
            totals["selected_spike"] += float((selected_angle / truth_step.amax(-1).clamp_min(1e-3) > 3).sum())
            rejected = ~allowed
            rejected_count = int(rejected.sum())
            if rejected_count:
                selected_rejected = chosen[rejected]
                rejected_rows = torch.arange(size, device=device)[rejected]
                truth_peak = truth_step[rejected].amax(-1).clamp_min(1e-3)
                rejected_metrics["sample0"]["rotation"] += float(per[rejected, 0].sum())
                rejected_metrics["sample0"]["floating"] += float(floating[rejected, 0].sum())
                rejected_metrics["sample0"]["rest_speed"] += float(rest_speed[rejected, 0].sum())
                rejected_metrics["sample0"]["spike"] += float(
                    (angle[rejected, 0].amax(-1) / truth_peak > 3).sum()
                )
                rejected_metrics["fallback"]["rotation"] += float(
                    per[rejected_rows, selected_rejected].sum()
                )
                rejected_metrics["fallback"]["floating"] += float(
                    floating[rejected_rows, selected_rejected].sum()
                )
                rejected_metrics["fallback"]["rest_speed"] += float(
                    rest_speed[rejected_rows, selected_rejected].sum()
                )
                rejected_metrics["fallback"]["spike"] += float(
                    (angle[rejected_rows, selected_rejected].amax(-1) / truth_peak > 3).sum()
                )
            rotation_cpu = rotation.cpu()
            for local in range(size):
                rest_mask = source_cpu["physics_rest"][local].numpy().astype(bool)
                if rest_mask.any():
                    rows = support_rows(
                        source_cpu["physics_reference"][local].numpy(), float(source_cpu["radius"][local]),
                        rotation_cpu[local].numpy(), rest_mask,
                    )
                    support_records.append(rows)
                    selected_support_terminal.append(rows[int(chosen[local])][0][-1])
            count += size
    flat = [row for episode in support_records for row in episode]
    margins = np.array([value for row in flat for value in row[0]])
    terminal = np.array([row[0][-1] for row in flat])
    result = {key: value / count for key, value in totals.items()}
    result.update({
        "consensus_accepted_episodes": consensus_accepted,
        "consensus_rejected_episodes": count - consensus_accepted,
        "consensus_acceptance_rate": consensus_accepted / count,
        "plurality_fallback_episodes": fallback_counts["plurality"],
        "zero_rest_fallback_episodes": fallback_counts["zero_rest"],
        "support_episodes": len(support_records),
        "support_unstable_frames": float((margins > 0).mean()),
        "support_terminal_unstable": float((terminal > 0).mean()),
        "support_committed_terminal_unstable": float(np.mean([
            episode[0][0][-1] > 0 for episode in support_records
        ])),
        "support_episode_has_stable_sample": float(np.mean([
            any(row[0][-1] <= 0 for row in episode) for episode in support_records
        ])),
        "support_mean_margin": float(margins.mean()),
        "selected_support_terminal_unstable": float((np.asarray(selected_support_terminal) > 0).mean()),
    })
    rejected_count = max(result["consensus_rejected_episodes"], 1)
    result["rejected_episode_metrics"] = {
        name: {key: value / rejected_count for key, value in values.items()}
        for name, values in rejected_metrics.items()
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"probe": "support_chart_v1", "face_mode": args.face_mode,
                      "conditioned_checkpoint": args.conditioned_checkpoint,
                      "shared_checkpoint": args.shared_checkpoint,
                      "onset_mode": args.onset_mode,
                      "rejected_fallback": args.rejected_fallback,
                      "final": result, "plurality_records": plurality_records,
                      "seed": args.seed, "sealed_test_used": False}, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
