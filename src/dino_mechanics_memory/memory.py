from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


PHASES = (2, 3, 4)


@dataclass(frozen=True)
class SourcePhase:
    uid: str
    split: str
    phase: int
    coordinates: Tensor
    deformation: Tensor
    contact: Tensor
    point_valid: Tensor
    dino: Tensor
    dino_valid: Tensor
    rollout: int = 0
    descriptor_uses_point_valid: bool = True

    def validate(self) -> None:
        if self.split != "train":
            raise ValueError("memory sources must come from train")
        if self.phase not in PHASES:
            raise ValueError(f"unsupported memory phase {self.phase}")
        n = self.coordinates.shape[0]
        if self.coordinates.shape != (n, 3) or self.deformation.shape != (n, 3):
            raise ValueError("coordinates and deformation must be [N,3]")
        if self.contact.shape != (n,) or self.point_valid.shape != (n,):
            raise ValueError("contact and point_valid must be [N]")
        expected = n if self.descriptor_uses_point_valid else self.dino.shape[0]
        if self.dino.shape[0] != expected or self.dino_valid.shape != (expected,):
            raise ValueError("DINO arrays must be pointwise or a compact object descriptor")

    def object_descriptor(self) -> Tensor:
        valid = self.dino_valid
        if getattr(self, "descriptor_uses_point_valid", True):
            valid = valid & self.point_valid
        if not valid.any():
            raise ValueError(f"source {self.uid} has no valid DINO")
        return F.normalize(self.dino[valid].float().mean(0), dim=0)

class V5MemoryBank:
    def __init__(self, entries: Iterable[SourcePhase], permitted_uids: Iterable[str]):
        self.entries = tuple(entries)
        self.permitted_uids = frozenset(permitted_uids)
        self.variant = "single_0"
        if len(self.permitted_uids) < 4:
            raise ValueError("memory bank requires at least four permitted UIDs")
        if not self.entries:
            raise ValueError("memory bank cannot be empty")
        for entry in self.entries:
            entry.validate()
            if entry.uid not in self.permitted_uids:
                raise ValueError(f"out-of-scope bank UID: {entry.uid}")
        keys = {(entry.uid, entry.phase) for entry in self.entries}
        required = {(uid, phase) for uid in self.permitted_uids for phase in PHASES}
        if keys != required:
            raise ValueError("bank must contain every phase for every permitted UID")
        self.by_key = {
            key: tuple(sorted(
                (entry for entry in self.entries if (entry.uid, entry.phase) == key),
                key=lambda entry: entry.rollout,
            ))
            for key in required
        }
        if any(
            len(values) != 1 or values[0].rollout != 0
            for values in self.by_key.values()
        ):
            raise ValueError("single_0 bank must contain exactly rollout zero per UID and phase")
        self.content_sha256 = self._hash()

    def _hash(self) -> str:
        digest = hashlib.sha256()
        for entry in sorted(self.entries, key=lambda item: (item.uid, item.phase)):
            digest.update(json.dumps({
                "uid": entry.uid, "split": entry.split,
                "phase": entry.phase, "rollout": entry.rollout,
            }, sort_keys=True).encode())
            if not getattr(entry, "descriptor_uses_point_valid", True):
                digest.update(b"descriptor_uses_point_valid:false")
            for value in (entry.coordinates, entry.deformation, entry.contact, entry.point_valid, entry.dino, entry.dino_valid):
                tensor = value.detach().cpu().contiguous()
                digest.update(str(tensor.dtype).encode())
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(tensor.numpy().tobytes())
        return digest.hexdigest()

    def descriptor(self, uid: str) -> Tensor:
        return self.by_key[(uid, PHASES[0])][0].object_descriptor()

    def manifest(self) -> dict:
        return {
            "version": "v5_training_only_compact_bank_v1",
            "variant": self.variant,
            "content_sha256": self.content_sha256,
            "splits": ["train"],
            "uids": sorted(self.permitted_uids),
            "phases": list(PHASES),
            "entries": [
                {
                    "uid": entry.uid,
                    "split": entry.split,
                    "phase": entry.phase,
                    "rollout": entry.rollout,
                    "points": int(entry.coordinates.shape[0]),
                    "valid_points": int(entry.point_valid.sum()),
                    "valid_dino": int(entry.dino_valid.sum()),
                }
                for entry in sorted(self.entries, key=lambda item: (item.uid, item.phase))
            ],
            "test_data_used": False,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save({"manifest": self.manifest(), "entries": self.entries}, temporary)
        temporary.replace(path)
        path.with_suffix(path.suffix + ".manifest.json").write_text(
            json.dumps(self.manifest(), indent=2) + "\n"
        )

    @classmethod
    def load(cls, path: str | Path, permitted_uids: Iterable[str]) -> "V5MemoryBank":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("manifest", {}).get("variant", "single_0") != "single_0":
            raise ValueError("only the retained Single-0 bank is supported")
        bank = cls(payload["entries"], permitted_uids)
        manifest = payload.get("manifest", {})
        if manifest.get("content_sha256") != bank.content_sha256:
            raise ValueError("memory bank content hash mismatch")
        return bank

    @staticmethod
    def query_descriptor(query_dino: Tensor, query_valid: Tensor) -> Tensor:
        """Masked-mean unit DINO descriptor for one query rollout."""
        if not query_valid.any():
            raise ValueError("query has no valid DINO")
        return F.normalize(query_dino[query_valid].float().mean(0), dim=0)

    def rank_candidates(
        self, query_uid: str, query: Tensor,
    ) -> list[tuple[float, str]]:
        """Leave-one-UID-out candidates ordered by increasing cosine distance.

        Ties break on UID so every ordering in this repository is deterministic.
        """
        candidates = sorted(uid for uid in self.permitted_uids if uid != query_uid)
        if not candidates:
            raise ValueError("insufficient leave-one-UID-out sources")
        return sorted(
            (float(1 - torch.dot(query, self.descriptor(uid).to(query))), uid)
            for uid in candidates
        )

    def retrieve_uids(
        self, query_uid: str, query_dino: Tensor, query_valid: Tensor,
        query_split: str, k: int = 3,
        *, experimental_variable_top_k: bool = False,
    ) -> list[str]:
        if query_split not in {"train", "validation", "test"}:
            raise ValueError("unknown query split")
        # Production retrieval stays fixed at top-3. Only an explicitly named
        # experimental caller may generalise k.
        if k != 3 and not experimental_variable_top_k:
            raise ValueError("V5 retrieval is fixed to top-3")
        if k < 1:
            raise ValueError("retrieval k must be positive")
        query = self.query_descriptor(query_dino, query_valid)
        ranked = self.rank_candidates(query_uid, query)
        if len(ranked) < k:
            raise ValueError("insufficient leave-one-UID-out sources")
        return [uid for _, uid in ranked[:k]]


class CompactSourceEncoder(nn.Module):
    """Compress a source phase into 32 latent mechanics tokens."""

    def __init__(self, hidden_dim: int = 128, heads: int = 4, tokens: int = 32):
        super().__init__()
        if tokens != 32:
            raise ValueError("V5 uses 32 compact tokens per source")
        self.tokens = nn.Parameter(torch.randn(tokens, hidden_dim) * 0.02)
        self.point_projection = nn.Linear(7, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.SiLU())

    def forward(self, coordinates: Tensor, deformation: Tensor, contact: Tensor, point_valid: Tensor) -> Tensor:
        # Inputs are [B,N,*]. DINO is intentionally absent.
        points = self.point_projection(torch.cat((coordinates, deformation, contact[..., None]), -1))
        safe_valid = point_valid.clone()
        empty = ~safe_valid.any(1)
        if empty.any():
            safe_valid[empty, 0] = True
            points = points.clone()
            points[empty, 0] = 0
        queries = self.tokens[None].expand(len(points), -1, -1)
        tokens, _ = self.attention(queries, points, points, key_padding_mask=~safe_valid, need_weights=False)
        return self.output(tokens)


def interpolate_phase_tokens(tokens: Tensor, event_time: Tensor) -> Tensor:
    """Linear interpolation of [B,K,3,M,H] tokens at event_time [-1,1]."""
    if tokens.shape[2] != 3:
        raise ValueError("expected three ordered phase token sets")
    value = event_time.clamp(-1, 1)
    lower_half = value <= 0
    alpha_low = value + 1
    alpha_high = value
    first = (1 - alpha_low)[..., None, None, None] * tokens[:, None, :, 0] + alpha_low[..., None, None, None] * tokens[:, None, :, 1]
    second = (1 - alpha_high)[..., None, None, None] * tokens[:, None, :, 1] + alpha_high[..., None, None, None] * tokens[:, None, :, 2]
    return torch.where(lower_half[..., None, None, None], first, second)


class MemoryFirstReader(nn.Module):
    """Decode full normalized deformation while preventing query-only leakage."""

    def __init__(self, query_dim: int, hidden_dim: int = 128, heads: int = 4, normalized_bound: float = 1.0):
        super().__init__()
        self.query = nn.Linear(query_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, heads, batch_first=True, bias=False,
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        self.normalized_bound = float(normalized_bound)

    def forward(self, query: Tensor, memory: Tensor | None, point_mask: Tensor, radius: Tensor) -> Tensor:
        b, t, n, _ = query.shape
        if memory is None:
            return query.new_zeros(b, t, n, 3)
        q = self.query(query).reshape(b * t, n, -1)
        mem = memory.reshape(b * t, memory.shape[2] * memory.shape[3], -1)
        attended, _ = self.attention(q, mem, mem, need_weights=False)
        # Subtract the query-only response. Zero-valued memory therefore cannot
        # masquerade as a deformation decoder driven solely by the query.
        decoded = self.decoder(torch.cat((q, attended), -1))
        query_only = self.decoder(torch.cat((q, torch.zeros_like(attended)), -1))
        normalized = torch.tanh(decoded - query_only).reshape(b, t, n, 3)
        mask = point_mask[:, None, :, None].to(normalized.dtype)
        raw = normalized * self.normalized_bound * radius[:, None, None, None] * mask
        return (
            raw - raw.sum(2, keepdim=True) / mask.sum(2, keepdim=True).clamp_min(1)
        ) * mask


class V5MemoryFirstModule(nn.Module):
    """Mandatory compact memory that directly predicts full deformation."""

    def __init__(self, query_dim: int, hidden_dim: int = 128, heads: int = 4, normalized_bound: float = 1.0):
        super().__init__()
        self.source_encoder = CompactSourceEncoder(hidden_dim, heads, tokens=32)
        self.reader = MemoryFirstReader(
            query_dim, hidden_dim, heads, normalized_bound,
        )

    @staticmethod
    def normalized_source(entry: SourcePhase, device: torch.device) -> tuple[Tensor, Tensor]:
        coordinates = entry.coordinates.to(device)
        deformation = entry.deformation.to(device)
        valid = entry.point_valid.to(device)
        radius = torch.linalg.vector_norm(
            coordinates, dim=-1,
        ).masked_fill(~valid, 0).amax().clamp_min(1e-6)
        return coordinates / radius, deformation / radius

    def encode_sources(self, bank: V5MemoryBank, selected_uids: list[list[str]], device: torch.device) -> Tensor:
        rows = []
        for uids in selected_uids:
            objects = []
            for uid in uids:
                phases = []
                for phase in PHASES:
                    rollout_tokens = []
                    for entry in bank.by_key[(uid, phase)]:
                        coordinates, deformation = self.normalized_source(entry, device)
                        rollout_tokens.append(self.source_encoder(
                            coordinates[None], deformation[None],
                            entry.contact.to(device)[None],
                            entry.point_valid.to(device)[None],
                        )[0])
                    # Single-0 has exactly one retained rollout per phase.
                    phases.append(torch.stack(rollout_tokens).mean(0))
                objects.append(torch.stack(phases))
            rows.append(torch.stack(objects))
        return torch.stack(rows)

    def forward(self, query: Tensor, event_time: Tensor, point_mask: Tensor, radius: Tensor, bank: V5MemoryBank, selected_uids: list[list[str]]) -> Tensor:
        source_tokens = self.encode_sources(bank, selected_uids, query.device)
        memory = interpolate_phase_tokens(source_tokens, event_time)
        return self.reader(query, memory, point_mask, radius)
