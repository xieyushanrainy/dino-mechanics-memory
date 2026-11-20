#!/usr/bin/env python3
# Archived visualisation helper; not part of the supported E15d entry point.
"""Export matched ground truth and E11b+E11d validation examples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like

from .contact_model import ContactDeformationAutoencoder
from .coupled_generation import CoupledPathContactLatentDenoiser, decode_contact_state
from .coupled_ranker import CoupledCandidateRanker, feature_slice
from .evaluate_joint import repeat
from .graph_model import ContactGraphRefiner, multiscale_knn
from .model import ProtectedDinoPathDenoiser, load_c1
from .physics_ranker import SettlingExpectationHead, state_aware_choice
from .train_contact_latent_diffusion import decode_pose
from .train_coupled_generation import decode_deformation, deformation_metrics
from .train_joint import prepare_joint
from .train_path import condition, normalized_dino


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = "161,35,70,207"


def parse_rows(value: str) -> list[int]:
    rows = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("--rows must contain distinct validation indices")
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--candidate-cache", default="runs/dino_soft_diffusion_v1/E11d_candidates.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--graph", default="runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt")
    parser.add_argument("--joint", default="runs/dino_soft_diffusion_v1/E11b_coupled_generation_best.pt")
    parser.add_argument("--ranker", default="runs/dino_soft_diffusion_v1/E11d_coupled_ranker_candidate_best.pt")
    parser.add_argument("--state-aware-ranker", default="")
    parser.add_argument("--physics-cache", default="runs/dino_soft_diffusion_v1/E12_physics_cache.pt")
    parser.add_argument("--output", default="exports/dino_soft_diffusion_v1/E11b_E11d_examples")
    parser.add_argument("--rows", type=parse_rows, default=parse_rows(DEFAULT_ROWS))
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=11104)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(); device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    raw = payload["validation"]
    data = prepare_joint(raw)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    data = normalized_dino(data, path_state["dino_mean"], path_state["dino_scale"])
    short, long = multiscale_knn(data["point_reference"], data["point_valid"])
    data["graph_short"], data["graph_long"] = short, long

    cached_candidates = torch.load(args.candidate_cache, map_location="cpu", weights_only=False)["validation"]
    rank_state = torch.load(args.ranker, map_location="cpu", weights_only=False)
    ranker = CoupledCandidateRanker(rank_state["feature_dim"]).to(device)
    ranker.load_state_dict(rank_state["model"]); ranker.eval()
    rank_features = feature_slice(cached_candidates, "candidate")
    rank_scores = []
    for start in range(0, len(rank_features), 32):
        rank_scores.append(ranker(
            rank_features[start:start + 32].to(device).float(),
            cached_candidates["valid"][start:start + 32].to(device),
        ).cpu())
    rank_scores = torch.cat(rank_scores)
    if args.state_aware_ranker:
        settling_state = torch.load(args.state_aware_ranker, map_location="cpu", weights_only=False)
        settling = SettlingExpectationHead(settling_state["visual_dim"]).to(device)
        settling.load_state_dict(settling_state["model"]); settling.eval()
        probability = torch.sigmoid(settling(
            cached_candidates["global_visual"].to(device).float(),
        )).cpu()
        physics = torch.load(args.physics_cache, map_location="cpu", weights_only=False)["validation"]
        selected, _ = state_aware_choice(
            rank_scores, physics, probability,
            settling_state["selected_jitter_weight"],
            settling_state["selected_settling_weight"],
        )
    else:
        selected = rank_scores.argmax(-1)

    state = torch.load(args.c1, map_location=device, weights_only=False)
    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    base_ae = ContactDeformationAutoencoder(ae_state["latent_dim"])
    base_ae.load_state_dict(ae_state["model"])
    graph = ContactGraphRefiner(base_ae).to(device)
    graph.load_state_dict(torch.load(args.graph, map_location="cpu", weights_only=False)["model"])
    graph.eval()
    checkpoint = torch.load(args.joint, map_location="cpu", weights_only=False)
    frames = data["token"].shape[1]; condition_dim = data["condition"].shape[-1] + 5
    prior = ProtectedDinoPathDenoiser(
        load_c1(state, condition_dim, frames, device), 6, condition_dim,
        data["dino_global"].shape[-1], frames,
    ).to(device)
    prior.load_state_dict(path_state["model"]); prior.eval()
    model = CoupledPathContactLatentDenoiser(
        prior, checkpoint["latent_dim"], condition_dim,
        data["dino_global"].shape[-1], frames,
    ).to(device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    latent_mean, latent_scale = checkpoint["latent_mean"].to(device), checkpoint["latent_scale"].to(device)
    contact_mean, contact_scale = checkpoint["contact_mean"].to(device), checkpoint["contact_scale"].to(device)
    deformation_scale = ae_state["deformation_scale"].to(device)
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    wanted = set(args.rows); generated = {}

    for start in range(0, len(data["token"]), args.batch):
        source = {key: value[start:start + args.batch].to(device) for key, value in data.items()}
        size = len(source["token"]); batch = {key: repeat(value, args.samples) for key, value in source.items()}
        plan = null_plan_like(batch["support_condition"]); cond = condition(batch, state, device, plan)
        path = torch.randn((size * args.samples, frames, 6), device=device, generator=generator)
        contact = torch.randn((size * args.samples, frames, 7), device=device, generator=generator)
        latent = torch.randn((size * args.samples, frames, checkpoint["latent_dim"]), device=device, generator=generator)
        for index in range(len(abar) - 1, -1, -1):
            step = torch.full((size * args.samples,), index, device=device, dtype=torch.long)
            clean_path, clean_contact, clean_latent = model(
                path, contact, latent, step, cond, batch["plane_features"],
                batch["physics_boundary_mask"], batch["dino_global"],
            )
            a = abar[index]
            def update(value, clean):
                clean = clean.clamp(-6, 6)
                epsilon = (value - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
                return torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon if index else clean
            path, contact, latent = update(path, clean_path), update(contact, clean_contact), update(latent, clean_latent)
        decoded_contact = decode_contact_state(
            contact, contact_mean, contact_scale, batch["point_reference"], batch["point_valid"],
        )
        deformation = decode_deformation(
            graph, latent * latent_scale + latent_mean, path, decoded_contact,
            batch, deformation_scale,
        )
        com, rotation = decode_pose(
            path, batch, state,
            torch.ones(size * args.samples, device=device, dtype=torch.bool),
        )
        path = path.reshape(size, args.samples, frames, 6)
        deformation = deformation.reshape(size, args.samples, frames, *deformation.shape[2:])
        com = com.reshape(size, args.samples, frames, 3)
        rotation = rotation.reshape(size, args.samples, frames, 3, 3)
        for local in range(size):
            row = start + local
            if row not in wanted:
                continue
            choice = int(selected[row])
            generated[row] = {
                "choice": choice,
                "path": path[local, choice].cpu(),
                "deformation": deformation[local, choice].cpu(),
                "com": com[local, choice].cpu(),
                "rotation": rotation[local, choice].cpu(),
            }
        print(f"generated {min(start + size, len(data['token']))}/{len(data['token'])}", flush=True)

    manifest = json.loads((ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json").read_text())
    manifest_rows = {row["uid"]: row for row in manifest["splits"]["validation"]}
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    records = []
    for example, row in enumerate(args.rows, 1):
        cached = raw[row]; uid = cached["asset"]; rollout = int(str(cached["scene"]).rsplit("_", 1)[-1])
        item = generated[row]
        point_reference = data["point_reference"][row].float()
        radius = data["radius"][row].float()
        canonical = point_reference[None] * radius
        truth = data["com"][row, :, None] + torch.einsum(
            "tni,tij->tnj", canonical + data["deformation"][row].float() * radius,
            data["rotation"][row].float(),
        )
        prediction = item["com"][:, None] + torch.einsum(
            "tni,tij->tnj", canonical + item["deformation"] * radius, item["rotation"],
        )
        observed = data["observed_com"][row, None] + torch.einsum(
            "ni,ij->nj", point_reference * radius, data["observed_rotation"][row],
        )
        prefix = observed[None].expand(2, -1, -1)
        trajectories = torch.stack((torch.cat((prefix, truth), 0), torch.cat((prefix, prediction), 0))).float()
        point_mask = data["target_point_valid"][row] & data["point_valid"][row, None]
        active = torch.cat((data["point_valid"][row, None].expand(2, -1), point_mask), 0)
        directory = output / f"example_{example:02d}_{uid}_rollout_{rollout:02d}"; directory.mkdir(parents=True, exist_ok=True)
        trajectory_path = directory / "trajectory.npz"
        np.savez_compressed(
            trajectory_path, point_positions=trajectories.numpy(),
            point_active=active[None].expand(2, -1, -1).numpy(),
            times=np.arange(trajectories.shape[1], dtype=np.float32) / 12.0,
        )
        lower, upper = trajectories.amin((0, 1, 2)), trajectories.amax((0, 1, 2))
        source = manifest_rows[uid]["environments"]["floor"]
        selected_rmse = float(cached_candidates["rmse"][row, item["choice"]])
        selected_direction = float(cached_candidates["direction"][row, item["choice"]])
        selected_amplitude = float(cached_candidates["amplitude"][row, item["choice"]])
        record = {
            "example": example, "validation_row": row, "uid": uid, "rollout": rollout,
            "selected_candidate": item["choice"], "candidate_count": args.samples,
            "labels": [
                "ground_truth",
                "E12b_state_aware_deployable" if args.state_aware_ranker
                else "E11b_plus_E11d_deployable",
            ],
            "trajectory": str(trajectory_path),
            "metadata": str((ROOT / "new_datasets" / source["source_root"] / source["metadata"]).resolve()),
            "glb": str((ROOT / "new_datasets/backupsoft/v4_resimulation_bundle_150/objects" / uid / "asset.glb").resolve()),
            "camera_target": [float(value) for value in (0.5 * (lower + upper))],
            "camera_scale": max(float((upper - lower).max()), 0.25),
            "selected_direction_cosine": selected_direction,
            "selected_rmse_radius": selected_rmse,
            "selected_amplitude_radius": selected_amplitude,
            "oracle_assisted_inference": False, "posthoc_projection": False,
        }
        (directory / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
    summary = {
        "model": (
            "E11b joint generation + E11d deformation ranking + E12b state-aware physics"
            if args.state_aware_ranker else
            "E11b joint generation + E11d candidate-only ranking"
        ),
        "selection": "fixed-seed validation episodes from distinct objects",
        "selection_seed": 1114, "generation_seed": args.seed,
        "oracle_assisted_inference": False, "posthoc_projection": False,
        "examples": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
