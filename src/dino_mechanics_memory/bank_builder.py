from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import DataLoader

from .data import dataset, targets_and_stages
from .memory import CompactSourceEncoder, PHASES, SourcePhase, V5MemoryBank, V5MemoryFirstModule


@torch.no_grad()
def build_training_bank(root, manifest, output: str | Path, seed: int = 42, variant: str = "single_0", soft_only: bool = False, permitted_uids: Iterable[str] | None = None) -> V5MemoryBank:
    """Build a training-only bank for Single-0 or encoded-token Multi-mean."""
    if variant not in {"single_0", "multi_mean"}:
        raise ValueError("bank variant must be single_0 or multi_mean")
    families = ("soft_body",) if soft_only else (
        ("rigid", "soft_body")
        if manifest.get("name") in {"dmm_external_force_v1", "dmm_deformation_pure_cohorts_v1_candidate"}
        else ("soft_body",)
    )
    # Retrieval requires one object descriptor, not a pointwise DINO copy in
    # every source phase.  Keep that descriptor only in the first phase.
    compact_dino = True
    source = dataset(root, manifest, "train", families=families, seed=seed)
    selected_uids = source.uids if permitted_uids is None else list(dict.fromkeys(permitted_uids))
    missing = set(selected_uids) - set(source.uids)
    if missing:
        raise ValueError(f"bank UID selection is outside the requested cohort: {sorted(missing)}")
    if len(selected_uids) < 4:
        raise ValueError("bank UID selection requires at least four objects")
    entries = []
    for uid in selected_uids:
        indices = sorted(source.by_uid[uid], key=lambda index: source.rows[index]["rollout"])
        if variant == "single_0":
            indices = [index for index in indices if source.rows[index]["rollout"] == 0]
            if len(indices) != 1:
                raise ValueError(f"{uid} must have exactly one retained rollout zero")
        for index in indices:
            sample = source[index]
            batch = {
                key: (value[None] if torch.is_tensor(value) else [value])
                for key, value in sample.items()
            }
            targets, stages = targets_and_stages(batch)
            labels = stages.labels[0, 1:]
            for phase in PHASES:
                candidates = torch.where(labels.eq(phase))[0]
                if len(candidates):
                    frame = int(candidates[len(candidates) // 2])
                    point_valid = batch["target_mask"][0, frame]
                    deformation = targets.displacement[0, frame]
                    contact = (
                        batch["target"][0, frame, :, 2] - batch["floor_z"][0]
                        <= 0.01 * targets.radius[0]
                    ) & point_valid
                    dino_valid = batch["dino_valid"][0]
                else:
                    point_valid = torch.zeros_like(batch["input_mask"][0])
                    deformation = torch.zeros_like(targets.reference_shape[0])
                    contact = torch.zeros_like(point_valid)
                    dino_valid = torch.zeros_like(batch["dino_valid"][0])
                source_dino = batch["dino"][0].cpu()
                source_dino_valid = dino_valid.cpu()
                if compact_dino:
                    if phase == PHASES[0]:
                        valid = batch["dino_valid"][0] & batch["input_mask"][0]
                        if not valid.any():
                            raise ValueError(f"{uid} rollout {sample['episode_id']} has no valid DINO descriptor")
                        source_dino = batch["dino"][0][valid].float().mean(0, keepdim=True).to(torch.float16).cpu()
                        source_dino_valid = torch.ones(1, dtype=torch.bool)
                    else:
                        source_dino = torch.zeros((1, 0), dtype=source_dino.dtype)
                        source_dino_valid = torch.zeros(1, dtype=torch.bool)
                entries.append(SourcePhase(
                    uid=uid, split="train", phase=phase,
                    coordinates=targets.reference_shape[0].cpu().clone(),
                    deformation=deformation.cpu().clone(), contact=contact.cpu().clone(),
                    point_valid=point_valid.cpu().clone(), dino=source_dino.contiguous().clone(),
                    dino_valid=source_dino_valid.contiguous().clone(), rollout=source.rows[index]["rollout"],
                    descriptor_uses_point_valid=not compact_dino,
                ))
            # Graphs are only needed to derive this rollout's phase labels.
            # Do not retain all 976 rollout graphs while building Multi-mean.
            source._graphs.pop((uid, source.rows[index]["environment"], source.rows[index]["rollout"]), None)
    bank = V5MemoryBank(entries, selected_uids, variant=variant)
    bank.save(output)
    return bank


@torch.no_grad()
def export_deployed_tokens(bank_path: str | Path, checkpoint_path: str | Path, output: str | Path, hidden_dim: int = 128, heads: int = 4) -> dict:
    """Export only the trained compact mechanics tokens, never raw DINO or source inputs."""
    raw = torch.load(bank_path, map_location="cpu", weights_only=False)
    bank = V5MemoryBank(raw["entries"], raw["manifest"]["uids"], raw["manifest"]["variant"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    encoder = CompactSourceEncoder(hidden_dim=hidden_dim, heads=heads)
    prefix = "memory.source_encoder."
    state = {key[len(prefix):]: value for key, value in checkpoint["model"].items() if key.startswith(prefix)}
    if not state:
        raise ValueError("memory checkpoint does not contain a compact source encoder")
    encoder.load_state_dict(state, strict=True)
    encoder.eval()
    rows = []
    for uid in sorted(bank.permitted_uids):
        phases = []
        for phase in PHASES:
            rollout_tokens = []
            for entry in bank.by_key[(uid, phase)]:
                coordinates, deformation = V5MemoryFirstModule.normalized_source(entry, torch.device("cpu"))
                rollout_tokens.append(encoder(
                    coordinates[None], deformation[None], entry.contact[None], entry.point_valid[None],
                )[0])
            phases.append(torch.stack(rollout_tokens).mean(0))
        rows.append(torch.stack(phases))
    tokens = torch.stack(rows).float().contiguous()
    # A single compact DINO descriptor remains for object retrieval.  Raw
    # pointwise descriptors are deliberately absent from the deployed payload.
    retrieval_descriptors = torch.stack([
        bank.descriptor(uid).to(torch.float16)
        for uid in sorted(bank.permitted_uids)
    ]).contiguous()
    manifest = {
        "contract": "v5_deployed_compact_mechanics_tokens_v1",
        "bank_variant": bank.variant,
        "bank_content_sha256": bank.content_sha256,
        "source_checkpoint": str(checkpoint_path),
        "uids": sorted(bank.permitted_uids),
        "shape": list(tokens.shape),
        "dtype": str(tokens.dtype),
        "mechanics_token_bytes": tokens.numel() * tokens.element_size(),
        "bytes_per_object": tokens[0].numel() * tokens.element_size(),
        "retrieval_descriptor_shape": list(retrieval_descriptors.shape),
        "retrieval_descriptor_bytes": retrieval_descriptors.numel() * retrieval_descriptors.element_size(),
        "total_bytes": tokens.numel() * tokens.element_size() + retrieval_descriptors.numel() * retrieval_descriptors.element_size(),
        "raw_dino_retained": False,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save({
        "manifest": manifest, "tokens": tokens,
        "retrieval_descriptors": retrieval_descriptors,
    }, temporary)
    temporary.replace(output)
    output.with_suffix(output.suffix + ".manifest.json").write_text(
        __import__("json").dumps(manifest, indent=2) + "\n"
    )
    return manifest
