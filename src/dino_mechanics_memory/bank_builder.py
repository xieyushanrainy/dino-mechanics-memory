from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import dataset, targets_and_stages
from .memory import PHASES, SourcePhase, V5MemoryBank


@torch.no_grad()
def build_training_bank(root, manifest, output: str | Path, seed: int = 42) -> V5MemoryBank:
    """Build a three-phase bank from every permitted training UID."""
    families = (
        ("rigid", "soft_body")
        if manifest.get("name") == "dmm_external_force_v1"
        else ("soft_body",)
    )
    compact_external_dino = manifest.get("name") == "dmm_external_force_v1"
    source = dataset(root, manifest, "train", families=families, seed=seed)
    entries = []
    for uid in source.uids:
        # Choose the first indexed episode deterministically. For the external
        # force cohort this is impulse rollout zero.
        sample = source[source.by_uid[uid][0]]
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
                # Preserve the existing V4.3 three-entry scope. A phase absent
                # for one UID becomes an explicitly empty entry, never a
                # fabricated target or an extra source phase.
                point_valid = torch.zeros_like(batch["input_mask"][0])
                deformation = torch.zeros_like(targets.reference_shape[0])
                contact = torch.zeros_like(point_valid)
                dino_valid = torch.zeros_like(batch["dino_valid"][0])
            source_dino = batch["dino"][0].cpu()
            source_dino_valid = dino_valid.cpu()
            if compact_external_dino:
                if phase == PHASES[0]:
                    source_dino = source_dino.to(torch.float16)
                    source_dino_valid = (
                        batch["dino_valid"][0] & batch["input_mask"][0]
                    ).cpu()
                else:
                    source_dino = source_dino[:, :0].clone()
                    source_dino_valid = torch.zeros_like(source_dino_valid)
            entries.append(SourcePhase(
                uid=uid,
                split="train",
                phase=phase,
                coordinates=targets.reference_shape[0].cpu().clone(),
                deformation=deformation.cpu().clone(),
                contact=contact.cpu().clone(),
                point_valid=point_valid.cpu().clone(),
                dino=source_dino.contiguous().clone(),
                dino_valid=source_dino_valid.contiguous().clone(),
                descriptor_uses_point_valid=not compact_external_dino,
            ))
    bank = V5MemoryBank(entries, source.uids)
    bank.save(output)
    return bank
