#!/usr/bin/env python3
# Archived visualisation helper; not part of the supported E15d entry point.
"""Export matched GT, oracle-contact, and deployable E10a2/E10e examples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like

from .contact_model import (
    ContactDeformationAutoencoder,
    ContactLatentDenoiser,
    ContactPatchPredictor,
    contact_features_from_prediction,
)
from .graph_model import ContactGraphRefiner, multiscale_knn
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_contact_latent_diffusion import decode_pose, geometry_contact, oracle_contact
from .train_joint import prepare_joint
from .train_path import condition, normalized_dino


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = "14,136,128"


def parse_rows(value: str) -> list[int]:
    rows = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("--rows must contain distinct validation indices")
    return rows


def select(data: dict[str, torch.Tensor], rows: list[int], device: torch.device) -> dict:
    index = torch.tensor(rows)
    return {key: value[index].to(device) for key, value in data.items()}


@torch.no_grad()
def reverse_path(model, abar, inputs, generator):
    batch, frames = inputs["token"].shape[:2]
    value = torch.randn((batch, frames, 6), device=inputs["token"].device, generator=generator)
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((batch,), index, device=value.device, dtype=torch.long)
        clean = model(
            value, step, inputs["condition"], inputs["plane_features"],
            inputs["physics_boundary_mask"], inputs["dino_global"],
        ).clamp(-6, 6)
        if index:
            a = abar[index]
            epsilon = (value - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
            value = torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon
        else:
            value = clean
    return value


@torch.no_grad()
def reverse_latent(model, initial, abar, path_token, contact, global_condition):
    value = initial.clone()
    batch = len(value)
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((batch,), index, device=value.device, dtype=torch.long)
        clean = model(value, path_token, contact, step, global_condition).clamp(-6, 6)
        if index:
            a = abar[index]
            epsilon = (value - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
            value = torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon
        else:
            value = clean
    return value


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--contact", default="runs/dino_soft_diffusion_v1/E8b_observed_mask_contact_predictor_best.pt")
    parser.add_argument("--graph", default="runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt")
    parser.add_argument("--oracle", default="runs/dino_soft_diffusion_v1/E8d_oracle_contact_latent_diffusion_best.pt")
    parser.add_argument("--deployable", default="runs/dino_soft_diffusion_v1/E10e_self_contact_graph_diffusion_best.pt")
    parser.add_argument("--output", default="exports/dino_soft_diffusion_v1/E10a2_oracle_deployable_examples")
    parser.add_argument("--rows", type=parse_rows, default=parse_rows(DEFAULT_ROWS))
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    raw_validation = payload["validation"]
    validation = prepare_joint(raw_validation)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    validation = normalized_dino(validation, path_state["dino_mean"], path_state["dino_scale"])
    short, long = multiscale_knn(validation["point_reference"], validation["point_valid"])
    validation["graph_short"], validation["graph_long"] = short, long
    batch = select(validation, args.rows, device)

    c1_state = torch.load(args.c1, map_location=device, weights_only=False)
    frames = batch["token"].shape[1]
    condition_dim = batch["condition"].shape[-1] + 5
    rigid_base = load_c1(c1_state, condition_dim, frames, device)
    path_model = ProtectedDinoPathDenoiser(
        rigid_base, 6, condition_dim, batch["dino_global"].shape[-1], frames,
    ).to(device)
    path_model.load_state_dict(path_state["model"])
    path_model.eval()

    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    base = ContactDeformationAutoencoder(ae_state["latent_dim"])
    base.load_state_dict(ae_state["model"])
    graph = ContactGraphRefiner(base).to(device)
    graph.load_state_dict(torch.load(args.graph, map_location="cpu", weights_only=False)["model"])
    graph.eval()

    predictor = ContactPatchPredictor().to(device)
    predictor.load_state_dict(torch.load(args.contact, map_location="cpu", weights_only=False)["model"])
    predictor.eval()

    oracle_state = torch.load(args.oracle, map_location="cpu", weights_only=False)
    deployable_state = torch.load(args.deployable, map_location="cpu", weights_only=False)
    oracle_model = ContactLatentDenoiser(
        oracle_state["latent_dim"], condition_dim + 32, frames,
    ).to(device)
    oracle_model.load_state_dict(oracle_state["model"])
    oracle_model.eval()
    deployable_model = ContactLatentDenoiser(
        deployable_state["latent_dim"], condition_dim + 32, frames,
    ).to(device)
    deployable_model.load_state_dict(deployable_state["model"])
    deployable_model.eval()

    plan = null_plan_like(batch["support_condition"])
    cond = condition(batch, c1_state, device, plan)
    batch["condition"] = cond
    dropped = torch.ones(len(args.rows), device=device, dtype=torch.bool)
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    path_token = reverse_path(path_model, abar, batch, generator)
    generated_com, generated_rotation = decode_pose(path_token, batch, c1_state, dropped)

    oracle_sequence, oracle_weight, oracle_active, _, oracle_rotation = oracle_contact(batch)
    deploy_sequence, deploy_weight, deploy_active, _, deploy_rotation = geometry_contact(
        path_token, batch, c1_state, dropped,
    )
    global_condition = torch.cat((cond, predictor.global_dino(batch["dino_global"])), -1)
    initial_latent = torch.randn(
        (len(args.rows), frames, oracle_state["latent_dim"]),
        device=device, generator=generator,
    )
    oracle_latent = reverse_latent(
        oracle_model, initial_latent, abar, path_token, oracle_sequence, global_condition,
    )
    deploy_latent = reverse_latent(
        deployable_model, initial_latent, abar, path_token, deploy_sequence, global_condition,
    )

    def decode(latent, state, weight, active, rotation):
        feature, profile, normal = contact_features_from_prediction(
            batch["point_reference"], rotation, weight, active,
        )
        return graph.decode(
            latent * state["latent_scale"].to(device) + state["latent_mean"].to(device),
            path_token, batch["point_reference"], batch["point_dino"], batch["point_valid"],
            feature, profile, normal, batch["graph_short"], batch["graph_long"],
        ) * ae_state["deformation_scale"].to(device)

    oracle_deformation = decode(
        oracle_latent, oracle_state, oracle_weight, oracle_active, oracle_rotation,
    )
    deploy_deformation = decode(
        deploy_latent, deployable_state, deploy_weight, deploy_active, deploy_rotation,
    )
    canonical = batch["point_reference"][:, None] * batch["radius"][:, None, None, None]

    def reconstruct(com, rotation, deformation):
        return com[:, :, None] + torch.einsum(
            "btni,btij->btnj",
            canonical + deformation * batch["radius"][:, None, None, None], rotation,
        )

    truth = reconstruct(batch["com"], batch["rotation"], batch["deformation"])
    oracle_position = reconstruct(generated_com, generated_rotation, oracle_deformation)
    deploy_position = reconstruct(generated_com, generated_rotation, deploy_deformation)
    observed = batch["observed_com"][:, None] + torch.einsum(
        "bni,bij->bnj", canonical[:, 0], batch["observed_rotation"],
    )
    prefix = observed[:, None].expand(-1, 2, -1, -1)
    point_mask = batch["target_point_valid"] & batch["point_valid"][:, None]

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json").read_text())
    manifest_rows = {row["uid"]: row for row in manifest["splits"]["validation"]}
    records = []
    labels = ["ground_truth", "E10a2_oracle_contact", "E10a2_E10e_deployable"]
    for local, row_index in enumerate(args.rows):
        cached = raw_validation[row_index]
        uid = cached["asset"]
        rollout = int(str(cached["scene"]).rsplit("_", 1)[-1])
        source = manifest_rows[uid]["environments"]["floor"]
        directory = output / f"example_{local + 1:02d}_{uid}_rollout_{rollout:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        trajectories = torch.stack((
            torch.cat((prefix[local], truth[local]), 0),
            torch.cat((prefix[local], oracle_position[local]), 0),
            torch.cat((prefix[local], deploy_position[local]), 0),
        )).cpu().float()
        active = torch.cat((
            batch["point_valid"][local, None].expand(2, -1), point_mask[local],
        ), 0)
        trajectory_path = directory / "trajectory.npz"
        np.savez_compressed(
            trajectory_path,
            point_positions=trajectories.numpy(),
            point_active=active[None].expand(3, -1, -1).cpu().numpy(),
            times=np.arange(trajectories.shape[1], dtype=np.float32) / 12.0,
        )
        lower, upper = trajectories.amin((0, 1, 2)), trajectories.amax((0, 1, 2))
        camera_target = 0.5 * (lower + upper)
        camera_scale = max(float((upper - lower).max()), 0.25)
        record = {
            "example": local + 1,
            "validation_row": row_index,
            "uid": uid,
            "family": cached["family"],
            "rollout": rollout,
            "labels": labels,
            "trajectory": str(trajectory_path),
            "metadata": str((ROOT / "new_datasets" / source["source_root"] / source["metadata"]).resolve()),
            "glb": str((ROOT / "new_datasets/backupsoft/v4_resimulation_bundle_150/objects" / uid / "asset.glb").resolve()),
            "camera_target": [float(value) for value in camera_target],
            "camera_scale": camera_scale,
            "matched_path_and_initial_latent_noise": True,
            "oracle_panel_uses_recorded_contact_pose_and_timing": True,
            "deployable_panel_uses_sampled_pose_geometry_contact": True,
            "deployable_panel_oracle_material_contact_or_future": False,
            "posthoc_projection": False,
        }
        (directory / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)

    summary = {
        "model": "E10a2 multiscale graph deformation decoder",
        "oracle_denoiser": str(Path(args.oracle).resolve()),
        "deployable_denoiser": str(Path(args.deployable).resolve()),
        "graph_checkpoint": str(Path(args.graph).resolve()),
        "seed": args.seed,
        "protocol": "matched E1b path and initial deformation latent noise",
        "oracle_assisted_panel": True,
        "deployable_panel_oracle_assisted": False,
        "posthoc_projection": False,
        "examples": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
