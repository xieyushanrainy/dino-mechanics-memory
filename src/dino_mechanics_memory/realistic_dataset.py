from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset_utils import point_permutation
from .graph_ops import build_mutual_knn_graph


class RealisticImpulseDataset(Dataset):
    """Adapt selected realistic_1k rollouts to the unchanged V5 contract."""

    def __init__(
        self, root: str | Path, manifest: dict, split: str,
        dino_mode: str = "real", seed: int = 42, families=None,
    ):
        if dino_mode not in {"real", "zero", "scene_shuffled", "point_shuffled"}:
            raise ValueError(dino_mode)
        self.root = Path(root)
        self.manifest = manifest
        self.split = split
        self.dino_mode = dino_mode
        self.seed = seed
        allowed = None if families is None else set(families)
        self.rows = []
        for source in manifest["splits"][split]:
            family = "soft_body" if source["cohort"] == "soft_inclusive" else "rigid"
            if allowed is not None and family not in allowed:
                continue
            for rollout in range(source["trajectory_count"]):
                self.rows.append({
                    **source,
                    "family": family,
                    "rollout": rollout,
                    "episode_id": f"{source['uid']}__impulse_{rollout}",
                })
        self.by_uid = defaultdict(list)
        for index, row in enumerate(self.rows):
            self.by_uid[row["uid"]].append(index)
        self.uids = sorted(self.by_uid)
        ordered = sorted(
            self.uids,
            key=lambda uid: hashlib.sha256(f"donor:{seed}:{uid}".encode()).hexdigest(),
        )
        self.donors = {
            uid: ordered[(index + 1) % len(ordered)]
            for index, uid in enumerate(ordered)
        } if ordered else {}
        self._static: dict[str, dict] = {}
        self._graphs: dict[tuple[str, int], dict] = {}
        self._sources = {row["uid"]: row for row in manifest["splits"][split]}

    def __len__(self) -> int:
        return len(self.rows)

    def _sample_path(self, uid: str) -> Path:
        return self.root / self._sources[uid]["sample"]

    def _metadata_path(self, uid: str) -> Path:
        return self.root / self._sources[uid]["metadata"]

    def _load_static(self, uid: str) -> dict:
        if uid not in self._static:
            with np.load(self._sample_path(uid), allow_pickle=False) as data:
                self._static[uid] = {
                    "dino": torch.from_numpy(data["dino_features"].astype(np.float32)),
                    "dino_valid": torch.from_numpy(data["dino_valid"].astype(bool)),
                }
            metadata = json.loads(self._metadata_path(uid).read_text())
            self._static[uid].update({
                "dt": float(metadata["time"]["time_step_s"]),
                "gravity": torch.tensor(
                    metadata["force"]["gravity_m_s2"], dtype=torch.float32,
                ),
                "floor_z": float(metadata["coordinate_system"]["floor_z_m"]),
            })
        return self._static[uid]

    def _graph(self, row: dict, reference: torch.Tensor, mask: torch.Tensor) -> dict:
        key = (row["uid"], row["rollout"])
        if key not in self._graphs:
            self._graphs[key] = build_mutual_knn_graph(
                reference, mask, candidate_k=12, max_neighbours=8,
            )
        return self._graphs[key]

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        with np.load(self._sample_path(row["uid"]), allow_pickle=False) as data:
            positions = torch.from_numpy(
                data["trajectory_positions_m"][row["rollout"]].astype(np.float32)
            )
            active = torch.from_numpy(
                data["point_active"][row["rollout"]].astype(bool)
            )
        static = self._load_static(row["uid"])
        donor = (
            self._load_static(self.donors[row["uid"]])
            if self.dino_mode == "scene_shuffled" else static
        )
        dino, dino_valid = donor["dino"], donor["dino_valid"]
        if self.dino_mode == "zero":
            dino = torch.zeros_like(dino)
        elif self.dino_mode == "point_shuffled":
            order = point_permutation(row["uid"], len(dino), self.seed)
            dino, dino_valid = dino[order], dino_valid[order]
        input_mask = active[0] & active[1]
        graph = self._graph(row, positions[0], input_mask)
        return {
            "uid": row["uid"],
            "episode_id": row["episode_id"],
            "family": row["family"],
            "panel": "impulse",
            "velocity_regime": "observed_impulse",
            "initial_velocity": torch.zeros(3, dtype=torch.float32),
            "x0": positions[0],
            "x1": positions[1],
            "target": positions[2:],
            "input_mask": input_mask,
            "target_mask": active[2:] & input_mask[None],
            "reference": positions[0],
            "dino": dino,
            "dino_valid": dino_valid,
            "dt": torch.tensor(static["dt"], dtype=torch.float32),
            "gravity": static["gravity"],
            "floor_z": torch.tensor(static["floor_z"], dtype=torch.float32),
            "boundary_point": torch.tensor(
                [[0.0, 0.0, static["floor_z"]]], dtype=torch.float32,
            ),
            "boundary_normal": torch.tensor(
                [[0.0, 0.0, 1.0]], dtype=torch.float32,
            ),
            "boundary_velocity": torch.zeros(1, 3, dtype=torch.float32),
            "boundary_mask": torch.ones(1, dtype=torch.bool),
            **graph,
        }
