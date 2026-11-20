#!/usr/bin/env python3
# Archived visualisation helper; not part of the supported E15d entry point.
"""Export deployable E16g validation samples beside ground truth for rendering."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.diffusion_rigid_trace_v1.core import cosine_schedule

from .consolidated_model import ConsolidatedPhysicsDiffusion, STATE_DIM
from .train_consolidated import (
    decode_and_feedback,
    decode_deformation,
    trunk_condition,
)
from .train_contact_latent_diffusion import decode_pose
from .train_coupled_generation import add_dissipation_targets
from .train_joint import prepare_joint
from .train_path import normalized_dino


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = "80,93,136,97,72,55"


def parse_rows(value: str) -> list[int]:
    rows = [int(item) for item in value.split(",") if item.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("rows must be a non-empty distinct list")
    return rows


@torch.no_grad()
def sample(model, batch, trajectory_state, norms, abar, seed: int):
    device = batch["token"].device
    generator = torch.Generator(device=device).manual_seed(seed)
    current = torch.randn(
        len(batch["token"]), batch["token"].shape[1], STATE_DIM,
        device=device, generator=generator,
    )
    condition = trunk_condition(batch, trajectory_state)
    contact_decoded = None
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full(
            (len(current),), index, device=device, dtype=torch.long,
        )
        clean = model.denoise(
            current, step, condition, batch["dino_global"],
            batch["plane_features"], batch["physics_boundary_mask"],
        ).clamp(-6, 6)
        clean, contact_decoded, _ = decode_and_feedback(
            model, clean, batch, trajectory_state, norms,
        )
        if index == 0:
            current = clean
        else:
            epsilon = (current - torch.sqrt(abar[index]) * clean) / torch.sqrt(
                1 - abar[index],
            ).clamp_min(1e-6)
            current = (
                torch.sqrt(abar[index - 1]) * clean
                + torch.sqrt(1 - abar[index - 1]) * epsilon
            )
    return current, contact_decoded


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--checkpoint", default="runs/dino_soft_diffusion_v1/E16g_consolidated_final.pt")
    parser.add_argument("--rows", type=parse_rows, default=parse_rows(DEFAULT_ROWS))
    parser.add_argument("--output", default="exports/dino_soft_diffusion_v1/E16g_examples")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=1618)
    args = parser.parse_args()
    device = torch.device(args.device)

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    raw_validation = payload["validation"]
    selected_raw = [raw_validation[row] for row in args.rows]
    data = add_dissipation_targets(prepare_joint(selected_raw))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    norms = {key: value.to(device) for key, value in checkpoint["normalization"].items()}
    trajectory_state = {
        key: value.to(device) for key, value in checkpoint["trajectory_state"].items()
    }
    data = normalized_dino(
        data, norms["dino_mean"].cpu(), norms["dino_scale"].cpu(),
    )
    model = ConsolidatedPhysicsDiffusion(
        data["condition"].shape[-1], data["dino_global"].shape[-1],
        data["point_dino"].shape[-1], data["token"].shape[1],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    batch = {key: value.to(device) for key, value in data.items()}
    _, abar = cosine_schedule(30, device)
    generated, contact_decoded = sample(
        model, batch, trajectory_state, norms, abar, args.seed,
    )
    path, _, latent, _ = model.split_state(generated)
    deformation = decode_deformation(
        model, latent * norms["latent_scale"] + norms["latent_mean"], path,
        contact_decoded, batch, checkpoint["deformation_scale"].to(device),
    )
    com, rotation = decode_pose(
        path, batch, trajectory_state,
        torch.ones(len(args.rows), device=device, dtype=torch.bool),
    )
    com, rotation, deformation = com.cpu(), rotation.cpu(), deformation.cpu()

    manifest = json.loads(
        (ROOT / "data/manifests/deformation_pure_cohorts_v1_candidate.json").read_text()
    )
    manifest_rows = {
        item["uid"]: item for item in manifest["splits"]["validation"]
    }
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for example, (validation_row, cached) in enumerate(
        zip(args.rows, selected_raw), 1,
    ):
        point_reference = data["point_reference"][example - 1].float()
        radius = data["radius"][example - 1].float()
        canonical = point_reference[None] * radius
        truth = data["com"][example - 1, :, None] + torch.einsum(
            "tni,tij->tnj",
            canonical + data["deformation"][example - 1].float() * radius,
            data["rotation"][example - 1].float(),
        )
        prediction = com[example - 1, :, None] + torch.einsum(
            "tni,tij->tnj",
            canonical + deformation[example - 1] * radius,
            rotation[example - 1],
        )
        observed = data["observed_com"][example - 1, None] + torch.einsum(
            "ni,ij->nj", point_reference * radius,
            data["observed_rotation"][example - 1],
        )
        prefix = observed[None].expand(2, -1, -1)
        trajectories = torch.stack((
            torch.cat((prefix, truth), 0),
            torch.cat((prefix, prediction), 0),
        )).float()
        point_mask = (
            data["target_point_valid"][example - 1]
            & data["point_valid"][example - 1, None]
        )
        active_mask = torch.cat((
            data["point_valid"][example - 1, None].expand(2, -1), point_mask,
        ), 0)

        uid = cached["asset"]
        rollout = int(str(cached["scene"]).rsplit("_", 1)[-1])
        cohort = "soft" if cached["family"] == "soft_body" else "rigid"
        directory = output / f"{cohort}_{example:02d}_{uid}_rollout_{rollout:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        trajectory_path = directory / "trajectory.npz"
        np.savez_compressed(
            trajectory_path,
            point_positions=trajectories.numpy(),
            point_active=active_mask[None].expand(2, -1, -1).numpy(),
            times=np.arange(trajectories.shape[1], dtype=np.float32) / 12.0,
        )
        lower = trajectories.amin((0, 1, 2))
        upper = trajectories.amax((0, 1, 2))
        source_manifest = manifest_rows[uid]["environments"]["floor"]
        record = {
            "example": example,
            "cohort": cohort,
            "validation_row": validation_row,
            "uid": uid,
            "rollout": rollout,
            "sample_seed": args.seed,
            "labels": ["ground truth", "E16g deployable sample"],
            "trajectory": str(trajectory_path),
            "metadata": str((
                ROOT / "new_datasets" / source_manifest["source_root"]
                / source_manifest["metadata"]
            ).resolve()),
            "glb": str((
                ROOT / "new_datasets/backupsoft/v4_resimulation_bundle_150/objects"
                / uid / "asset.glb"
            ).resolve()),
            "camera_target": [float(value) for value in (0.5 * (lower + upper))],
            "camera_scale": max(float((upper - lower).max()), 0.25),
            "oracle_assisted_inference": False,
            "posthoc_projection": False,
        }
        (directory / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)

    summary = {
        "model": "E16g consolidated mixed rigid/soft diffusion",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "selection": "fixed validation examples: three soft and three rigid",
        "sample_seed": args.seed,
        "oracle_assisted_inference": False,
        "posthoc_projection": False,
        "examples": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
