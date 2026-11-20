#!/usr/bin/env python3
# Archived visualisation helper; not part of the supported E15d entry point.
"""Export matched-noise E15d/E16g validation trajectories beside ground truth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like

from .consolidated_model import ConsolidatedPhysicsDiffusion, STATE_DIM
from .contact_model import ContactDeformationAutoencoder
from .coupled_generation import decode_contact_state
from .graph_model import ContactGraphRefiner, multiscale_knn
from .model import ProtectedDinoPathDenoiser, load_c1
from .patch_wrench_generation import (
    DynamicPointPressureDecoder,
    GeometryWrenchFeedback,
    PATCH_WRENCH_DIM,
    PatchWrenchFeedbackDenoiser,
)
from .train_consolidated import (
    decode_and_feedback,
    decode_deformation as decode_e16_deformation,
    trunk_condition,
)
from .train_contact_latent_diffusion import decode_pose
from .train_coupled_generation import (
    add_dissipation_targets,
    decode_deformation as decode_e15_deformation,
)
from .train_joint import prepare_joint
from .train_patch_wrench_generation import (
    decode_generated_patch,
    refine_with_dynamic_feedback,
)
from .train_path import condition, normalized_dino


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = "118,160,62,33,156,30,7,41"


def parse_rows(value: str) -> list[int]:
    rows = [int(item) for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("rows must be a non-empty distinct list")
    return rows


def ddim_update(value, clean, index, abar):
    clean = clean.clamp(-6, 6)
    if index == 0:
        return clean
    epsilon = (value - torch.sqrt(abar[index]) * clean) / torch.sqrt(
        1 - abar[index],
    ).clamp_min(1e-6)
    return (
        torch.sqrt(abar[index - 1]) * clean
        + torch.sqrt(1 - abar[index - 1]) * epsilon
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--e15", default="runs/dino_soft_diffusion_v1/E15d_generated_rollin_best.pt")
    parser.add_argument("--e16", default="runs/dino_soft_diffusion_v1/E16g_consolidated_final.pt")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--graph", default="runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt")
    parser.add_argument("--rows", type=parse_rows, default=parse_rows(DEFAULT_ROWS))
    parser.add_argument("--output", default="exports/dino_soft_diffusion_v1/E15d_vs_E16g_more_examples")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=20261108)
    args = parser.parse_args()
    device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    raw_validation = payload["validation"]
    selected_raw = [raw_validation[row] for row in args.rows]
    base_data = add_dissipation_targets(prepare_joint(selected_raw))
    frames = base_data["token"].shape[1]
    _, abar = cosine_schedule(30, device)

    # E15d retains the frozen C1/E1b path prior and E10a2 graph decoder.
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    data15 = normalized_dino(
        {key: value.clone() if torch.is_tensor(value) else value for key, value in base_data.items()},
        path_state["dino_mean"], path_state["dino_scale"],
    )
    graph_short, graph_long = multiscale_knn(
        data15["point_reference"], data15["point_valid"],
    )
    data15["graph_short"], data15["graph_long"] = graph_short, graph_long
    trajectory15 = torch.load(args.c1, map_location=device, weights_only=False)
    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    autoencoder = ContactDeformationAutoencoder(ae_state["latent_dim"])
    autoencoder.load_state_dict(ae_state["model"])
    graph = ContactGraphRefiner(autoencoder).to(device)
    graph.load_state_dict(torch.load(args.graph, map_location="cpu", weights_only=False)["model"])
    graph.eval()
    condition_dim = data15["condition"].shape[-1] + 5
    prior = ProtectedDinoPathDenoiser(
        load_c1(trajectory15, condition_dim, frames, device), 6, condition_dim,
        data15["dino_global"].shape[-1], frames,
    ).to(device)
    prior.load_state_dict(path_state["model"])
    prior.eval()
    checkpoint15 = torch.load(args.e15, map_location="cpu", weights_only=False)
    model15 = PatchWrenchFeedbackDenoiser(
        prior, ae_state["latent_dim"], condition_dim,
        data15["dino_global"].shape[-1], frames,
    ).to(device)
    model15.load_state_dict(checkpoint15["model"])
    model15.eval()
    pressure15 = DynamicPointPressureDecoder(data15["point_dino"].shape[-1]).to(device)
    pressure15.load_state_dict(checkpoint15["pressure_decoder"])
    pressure15.eval()
    feedback15 = GeometryWrenchFeedback().to(device)
    feedback15.load_state_dict(checkpoint15["geometry_feedback"])
    feedback15.eval()
    latent_mean15, latent_scale15, contact_mean15, contact_scale15, patch_mean15, patch_scale15 = [
        checkpoint15[key].to(device) for key in (
            "latent_mean", "latent_scale", "contact_mean", "contact_scale",
            "patch_mean", "patch_scale",
        )
    ]

    # E16g contains every learned post-trunk component in one checkpoint.
    checkpoint16 = torch.load(args.e16, map_location="cpu", weights_only=False)
    norms16 = {key: value.to(device) for key, value in checkpoint16["normalization"].items()}
    trajectory16 = {
        key: value.to(device) for key, value in checkpoint16["trajectory_state"].items()
    }
    data16 = normalized_dino(
        {key: value.clone() if torch.is_tensor(value) else value for key, value in base_data.items()},
        norms16["dino_mean"].cpu(), norms16["dino_scale"].cpu(),
    )
    model16 = ConsolidatedPhysicsDiffusion(
        data16["condition"].shape[-1], data16["dino_global"].shape[-1],
        data16["point_dino"].shape[-1], frames,
    ).to(device)
    model16.load_state_dict(checkpoint16["model"])
    model16.eval()

    batch15 = {key: value.to(device) for key, value in data15.items()}
    batch16 = {key: value.to(device) for key, value in data16.items()}
    count = len(args.rows)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    shared_noise = torch.randn(
        count, frames, STATE_DIM, device=device, generator=generator,
    )

    # E15d reverse process using the same 49-channel initial noise as E16g.
    path15 = shared_noise[..., :6].clone()
    contact15 = shared_noise[..., 6:13].clone()
    latent15 = shared_noise[..., 13:37].clone()
    patch15 = shared_noise[..., 37:37 + PATCH_WRENCH_DIM].clone()
    condition15 = condition(
        batch15, trajectory15, device, null_plan_like(batch15["support_condition"]),
    )
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((count,), index, device=device, dtype=torch.long)
        clean15 = model15(
            path15, contact15, latent15, patch15, step, condition15,
            batch15["plane_features"], batch15["physics_boundary_mask"],
            batch15["dino_global"],
        )
        clean15, _ = refine_with_dynamic_feedback(
            clean15, batch15, trajectory15, patch_mean15, patch_scale15,
            contact_mean15, contact_scale15, pressure15, feedback15,
        )
        path15, contact15, latent15, patch15 = [
            ddim_update(value, clean, index, abar)
            for value, clean in zip(
                (path15, contact15, latent15, patch15), clean15,
            )
        ]
    patch_decoded15 = decode_generated_patch(
        patch15, contact15, patch_mean15, patch_scale15,
        contact_mean15, contact_scale15, batch15, pressure15,
        path15, trajectory15,
    )
    contact_decoded15 = decode_contact_state(
        contact15, contact_mean15, contact_scale15,
        batch15["point_reference"], batch15["point_valid"],
    )
    contact_decoded15 = (
        contact_decoded15[0], patch_decoded15[4], *contact_decoded15[2:],
    )
    deformation15 = decode_e15_deformation(
        graph, latent15 * latent_scale15 + latent_mean15, path15,
        contact_decoded15, batch15, ae_state["deformation_scale"].to(device),
    )
    com15, rotation15 = decode_pose(
        path15, batch15, trajectory15,
        torch.ones(count, device=device, dtype=torch.bool),
    )

    # E16g reverse process.
    current16 = shared_noise.clone()
    condition16 = trunk_condition(batch16, trajectory16)
    contact_decoded16 = None
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((count,), index, device=device, dtype=torch.long)
        clean16 = model16.denoise(
            current16, step, condition16, batch16["dino_global"],
            batch16["plane_features"], batch16["physics_boundary_mask"],
        ).clamp(-6, 6)
        clean16, contact_decoded16, _ = decode_and_feedback(
            model16, clean16, batch16, trajectory16, norms16,
        )
        current16 = ddim_update(current16, clean16, index, abar)
    path16, _, latent16, _ = model16.split_state(current16)
    deformation16 = decode_e16_deformation(
        model16, latent16 * norms16["latent_scale"] + norms16["latent_mean"],
        path16, contact_decoded16, batch16,
        checkpoint16["deformation_scale"].to(device),
    )
    com16, rotation16 = decode_pose(
        path16, batch16, trajectory16,
        torch.ones(count, device=device, dtype=torch.bool),
    )

    com15, rotation15, deformation15 = com15.cpu(), rotation15.cpu(), deformation15.cpu()
    com16, rotation16, deformation16 = com16.cpu(), rotation16.cpu(), deformation16.cpu()
    manifest = json.loads(
        (ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json").read_text()
    )
    manifest_rows = {item["uid"]: item for item in manifest["splits"]["validation"]}
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for example, (validation_row, cached) in enumerate(zip(args.rows, selected_raw), 1):
        index = example - 1
        reference = base_data["point_reference"][index].float()
        radius = base_data["radius"][index].float()
        canonical = reference[None] * radius
        truth = base_data["com"][index, :, None] + torch.einsum(
            "tni,tij->tnj",
            canonical + base_data["deformation"][index].float() * radius,
            base_data["rotation"][index].float(),
        )
        prediction15 = com15[index, :, None] + torch.einsum(
            "tni,tij->tnj", canonical + deformation15[index] * radius,
            rotation15[index],
        )
        prediction16 = com16[index, :, None] + torch.einsum(
            "tni,tij->tnj", canonical + deformation16[index] * radius,
            rotation16[index],
        )
        observed = base_data["observed_com"][index, None] + torch.einsum(
            "ni,ij->nj", reference * radius, base_data["observed_rotation"][index],
        )
        prefix = observed[None].expand(2, -1, -1)
        trajectories = torch.stack((
            torch.cat((prefix, truth), 0),
            torch.cat((prefix, prediction15), 0),
            torch.cat((prefix, prediction16), 0),
        )).float()
        point_mask = (
            base_data["target_point_valid"][index]
            & base_data["point_valid"][index, None]
        )
        active_mask = torch.cat((
            base_data["point_valid"][index, None].expand(2, -1), point_mask,
        ), 0)
        uid = cached["asset"]
        rollout = int(str(cached["scene"]).rsplit("_", 1)[-1])
        cohort = "soft" if cached["family"] == "soft_body" else "rigid"
        directory = output / f"{cohort}_{example:02d}_{uid}_rollout_{rollout:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        trajectory_path = directory / "trajectory.npz"
        np.savez_compressed(
            trajectory_path, point_positions=trajectories.numpy(),
            point_active=active_mask[None].expand(3, -1, -1).numpy(),
            times=np.arange(trajectories.shape[1], dtype=np.float32) / 12.0,
        )
        lower, upper = trajectories.amin((0, 1, 2)), trajectories.amax((0, 1, 2))
        source_manifest = manifest_rows[uid]["environments"]["floor"]
        record = {
            "example": example, "cohort": cohort,
            "validation_row": validation_row, "uid": uid, "rollout": rollout,
            "shared_noise_seed": args.seed,
            "labels": ["ground truth", "E15d", "E16g"],
            "trajectory": str(trajectory_path),
            "metadata": str((
                ROOT / "new_datasets" / source_manifest["source_root"]
                / source_manifest["metadata"]
            ).resolve()),
            "glb": str((
                ROOT / "new_datasets/backupsoft/v4_resimulation_bundle_150/objects"
                / uid / "asset.glb"
            ).resolve()),
            "camera_target": [float(value) for value in .5 * (lower + upper)],
            "camera_scale": max(float((upper - lower).max()), .25),
            "oracle_assisted_inference": False,
            "posthoc_projection": False,
        }
        (directory / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
    summary = {
        "comparison": "ground truth vs E15d vs E16g",
        "selection": "eight fresh validation objects: four soft and four rigid",
        "rows": args.rows, "shared_noise_seed": args.seed,
        "oracle_assisted_inference": False, "posthoc_projection": False,
        "examples": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
