#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""Export exact cached E13a+E13c validation choices beside ground truth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit_e12a_physics_selector import ranker_scores
from .audit_e13c_dissipative_selector import choose
from .contact_model import ContactDeformationAutoencoder
from .graph_model import ContactGraphRefiner, multiscale_knn
from .train_contact_latent_diffusion import decode_pose
from .train_coupled_generation import decode_deformation
from .train_joint import prepare_joint
from .train_path import normalized_dino


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = "80,93,136,97,72,55"


def parse_rows(value):
    rows = [int(item) for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("rows must be distinct")
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--candidates", default="runs/dino_soft_diffusion_v1/E13c_candidates.pt")
    parser.add_argument("--ranker", default="runs/dino_soft_diffusion_v1/E13c_admissible_ranker_best.pt")
    parser.add_argument("--joint", default="runs/dino_soft_diffusion_v1/E13a_dissipative_generation_best.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--graph", default="runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt")
    parser.add_argument("--rows", type=parse_rows, default=parse_rows(DEFAULT_ROWS))
    parser.add_argument("--output", default="exports/dino_soft_diffusion_v1/E13a_E13c_examples")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(); device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    raw = payload["validation"]
    data = prepare_joint(raw)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    data = normalized_dino(data, path_state["dino_mean"], path_state["dino_scale"])
    short, long = multiscale_knn(data["point_reference"], data["point_valid"])
    data["graph_short"], data["graph_long"] = short, long
    candidates = torch.load(args.candidates, map_location="cpu", weights_only=False)["validation"]
    rank_state = torch.load(args.ranker, map_location="cpu", weights_only=False)
    score = ranker_scores(candidates, rank_state, device)
    selected = choose(score, candidates)

    state = torch.load(args.c1, map_location=device, weights_only=False)
    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    base = ContactDeformationAutoencoder(ae_state["latent_dim"])
    base.load_state_dict(ae_state["model"])
    graph = ContactGraphRefiner(base).to(device)
    graph.load_state_dict(torch.load(args.graph, map_location="cpu", weights_only=False)["model"])
    graph.eval()
    deformation_scale = ae_state["deformation_scale"].to(device)
    joint_state = torch.load(args.joint, map_location="cpu", weights_only=False)
    latent_dim = joint_state["latent_dim"]
    latent_mean = joint_state["latent_mean"].to(device)
    latent_scale = joint_state["latent_scale"].to(device)

    manifest = json.loads((ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json").read_text())
    manifest_rows = {item["uid"]: item for item in manifest["splits"]["validation"]}
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    records = []
    for example, row in enumerate(args.rows, 1):
        choice = int(selected[row])
        source = {key: value[row:row + 1].to(device) for key, value in data.items()}
        candidate = candidates["candidate"][row, choice].to(device).float()[None]
        path = candidate[..., :6]
        sequence = candidate[..., 6:13]
        latent = candidate[..., 13:13 + latent_dim]
        active, anchor, normal = sequence[..., 0], sequence[..., 1:4], sequence[..., 4:7]
        distance = torch.linalg.vector_norm(
            source["point_reference"][:, None].float() - anchor[:, :, None], dim=-1,
        )
        weight = torch.softmax(
            (-distance.square() / 0.08).masked_fill(~source["point_valid"][:, None], -1e4), -1,
        )
        contact = (sequence, weight, active, anchor, normal)
        deformation = decode_deformation(
            graph, latent * latent_scale + latent_mean, path, contact, source, deformation_scale,
        )[0].cpu()
        com, rotation = decode_pose(
            path, source, state, torch.ones(1, device=device, dtype=torch.bool),
        )
        com, rotation = com[0].cpu(), rotation[0].cpu()

        point_reference = data["point_reference"][row].float()
        radius = data["radius"][row].float()
        canonical = point_reference[None] * radius
        truth = data["com"][row, :, None] + torch.einsum(
            "tni,tij->tnj", canonical + data["deformation"][row].float() * radius,
            data["rotation"][row].float(),
        )
        prediction = com[:, None] + torch.einsum(
            "tni,tij->tnj", canonical + deformation * radius, rotation,
        )
        observed = data["observed_com"][row, None] + torch.einsum(
            "ni,ij->nj", point_reference * radius, data["observed_rotation"][row],
        )
        prefix = observed[None].expand(2, -1, -1)
        trajectories = torch.stack((torch.cat((prefix, truth), 0), torch.cat((prefix, prediction), 0))).float()
        point_mask = data["target_point_valid"][row] & data["point_valid"][row, None]
        active_mask = torch.cat((data["point_valid"][row, None].expand(2, -1), point_mask), 0)

        cached = raw[row]; uid = cached["asset"]
        rollout = int(str(cached["scene"]).rsplit("_", 1)[-1])
        cohort = "soft" if cached["family"] == "soft_body" else "rigid"
        directory = output / f"{cohort}_{example:02d}_{uid}_rollout_{rollout:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        trajectory_path = directory / "trajectory.npz"
        np.savez_compressed(
            trajectory_path, point_positions=trajectories.numpy(),
            point_active=active_mask[None].expand(2, -1, -1).numpy(),
            times=np.arange(trajectories.shape[1], dtype=np.float32) / 12.0,
        )
        lower, upper = trajectories.amin((0, 1, 2)), trajectories.amax((0, 1, 2))
        source_manifest = manifest_rows[uid]["environments"]["floor"]
        record = {
            "example": example, "cohort": cohort, "validation_row": row,
            "uid": uid, "rollout": rollout, "selected_candidate": choice,
            "candidate_count": int(candidates["samples"]),
            "labels": ["ground truth", "E13a + E13c"],
            "trajectory": str(trajectory_path),
            "metadata": str((ROOT / "new_datasets" / source_manifest["source_root"] / source_manifest["metadata"]).resolve()),
            "glb": str((ROOT / "new_datasets/backupsoft/v4_resimulation_bundle_150/objects" / uid / "asset.glb").resolve()),
            "camera_target": [float(value) for value in (0.5 * (lower + upper))],
            "camera_scale": max(float((upper - lower).max()), 0.25),
            "selected_direction_cosine": float(candidates["direction"][row, choice]),
            "selected_rmse_radius": float(candidates["rmse"][row, choice]),
            "selected_amplitude_radius": float(candidates["amplitude"][row, choice]),
            "admissible": bool(candidates["admissible"][row, choice]),
            "apex_valid": bool(candidates["apex_valid"][row, choice]),
            "nonpenetrating": bool(candidates["nonpenetrating"][row, choice]),
            "settled": bool(candidates["settled"][row, choice]),
            "deformed_support_valid": bool(candidates["deformed_support_valid"][row, choice]),
            "oracle_assisted_inference": False, "posthoc_projection": False,
        }
        (directory / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
    summary = {
        "model": "E13a dissipative generator + E13c intrinsic gate and admissible ranker",
        "selection": "deterministic random validation examples, three soft and three rigid",
        "selection_seed": 1319, "candidate_seed": int(candidates["seed"]),
        "oracle_assisted_inference": False, "posthoc_projection": False,
        "examples": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
