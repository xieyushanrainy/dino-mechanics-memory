from __future__ import annotations

import json
import hashlib
from pathlib import Path

import torch
from torch import Tensor

from .canonical_geometry import CanonicalTargets, canonical_targets
from .event_stages import StageMetadata, derive_impact_stages
from .trajectory_dataset import MODEL_INPUT_KEYS, V41TrajectoryDataset, validate_v41_manifest
from .realistic_dataset import RealisticImpulseDataset

from .config import MANIFEST_FILE_SHA256, SPLIT_CONTENT_SHA256
from .provenance import file_sha256, validate_split_manifest


# Manifests validated by their own content hash plus a cross-split leakage check,
# rather than by the frozen file hash the legacy v4.1 path uses. v3 is v2 with the
# unused eligible rigid objects added to TRAIN only; its validation and test splits
# are byte-identical to v2, so the sealed test stays sealed.
SELF_VALIDATING_MANIFESTS = {
    "dmm_external_force_v1",
    "dmm_realistic_floor_rigid_v1",
    "dmm_rigid_multiboundary_v2",
    "dmm_rigid_multiboundary_v3",
    "dmm_deformation_pure_cohorts_v1_candidate",
}


def load_manifest(path: str | Path) -> dict:
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest.get("name") in SELF_VALIDATING_MANIFESTS:
        claimed = manifest.get("manifest_content_sha256")
        content = dict(manifest)
        content.pop("manifest_content_sha256", None)
        actual = hashlib.sha256(
            json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if claimed != actual:
            raise ValueError("external-force manifest content hash mismatch")
        groups = [
            {row["uid"] for row in manifest["splits"][split]}
            for split in ("train", "validation", "test")
        ]
        if any(left & right for i, left in enumerate(groups) for right in groups[i + 1:]):
            raise ValueError("UID leakage across external-force splits")
        return manifest
    if file_sha256(path) != MANIFEST_FILE_SHA256:
        raise ValueError("split manifest physical file hash mismatch")
    validate_v41_manifest(manifest)
    validate_split_manifest(manifest, SPLIT_CONTENT_SHA256)
    return manifest


def dataset(root: str | Path, manifest: dict, split: str, *, families=None, seed: int = 42, allow_sealed_test: bool = False) -> V41TrajectoryDataset:
    if split == "test" and not allow_sealed_test:
        raise ValueError("sealed test loading requires a separate explicit workflow")
    if manifest.get("name") in SELF_VALIDATING_MANIFESTS:
        return RealisticImpulseDataset(
            root, manifest, split, dino_mode="real", seed=seed,
            families=families,
        )
    return V41TrajectoryDataset(
        root, manifest, split, dino_mode="real", seed=seed, families=families,
    )


@torch.no_grad()
def targets_and_stages(batch: dict) -> tuple[CanonicalTargets, StageMetadata]:
    targets = canonical_targets(
        batch["x1"], batch["target"], batch["input_mask"], batch["target_mask"],
    )
    stages = derive_impact_stages(
        batch["x1"], batch["target"], batch["input_mask"], batch["target_mask"],
        batch["neighbour_indices"], batch["neighbour_mask"],
        batch["rest_edge_lengths"], batch["dt"], batch["gravity"], batch["floor_z"],
        batch.get("boundary_point"), batch.get("boundary_normal"),
        batch.get("boundary_mask"),
    )
    return targets, stages


@torch.no_grad()
def interaction_labels(batch: dict, targets: CanonicalTargets, stages: StageMetadata, contact_radius_fraction: float = 0.01) -> tuple[Tensor, Tensor, Tensor]:
    radius = targets.radius[:, None, None]
    if all(key in batch for key in ("boundary_point", "boundary_normal", "boundary_mask")):
        normal = torch.nn.functional.normalize(batch["boundary_normal"], dim=-1, eps=1e-8)
        delta = batch["target"][..., None, :] - batch["boundary_point"][:, None, None]
        distance = torch.einsum("btnmi,bmi->btnm", delta, normal)
        distance = distance.masked_fill(~batch["boundary_mask"][:, None, None], torch.inf)
        gap = distance.amin(-1)
    else:
        gap = batch["target"][..., 2] - batch["floor_z"][:, None, None]
    contact = (gap <= contact_radius_fraction * radius) & batch["target_mask"]
    frames = batch["target"].shape[1]
    saved_index = torch.arange(1, frames + 1, device=batch["target"].device)[None]
    onset = stages.contact_onset[:, None]
    peak = ((stages.peak_start + stages.peak_end) // 2)[:, None]
    duration = (peak - onset).clamp_min(1)
    event_time = (2 * (saved_index - onset) / duration - 1).clamp(-1, 1).to(batch["target"].dtype)
    event_valid = (onset >= 0) & (peak > onset)
    event_time = torch.where(event_valid, event_time, torch.zeros_like(event_time))
    return contact.detach(), event_time.detach(), event_valid.expand_as(event_time).detach()


def model_inputs(batch: dict) -> dict:
    result = {key: batch[key] for key in MODEL_INPUT_KEYS}
    for key in (
        "boundary_point", "boundary_normal",
        "boundary_velocity", "boundary_mask",
    ):
        if key in batch:
            result[key] = batch[key]
    return result
