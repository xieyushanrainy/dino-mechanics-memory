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
        multi_boundary = "environments" in manifest["splits"][split][0]
        for source in manifest["splits"][split]:
            family = "soft_body" if source["cohort"] in {"soft_inclusive", "pure_soft"} else "rigid"
            if allowed is not None and family not in allowed:
                continue
            environments = source.get("environments") if multi_boundary else {
                "floor": {
                    "sample": source["sample"], "metadata": source["metadata"],
                    "retained_rollouts": list(range(source["trajectory_count"])),
                    "boundary_planes": None,
                }
            }
            for environment, episode_source in sorted(environments.items()):
                for rollout in episode_source["retained_rollouts"]:
                    self.rows.append({
                        **source, **episode_source,
                        "family": family, "environment": environment,
                        "rollout": rollout,
                        "episode_id": f"{source['uid']}__{environment}__impulse_{rollout}",
                    })
        self.by_uid = defaultdict(list)
        for index, row in enumerate(self.rows):
            self.by_uid[row["uid"]].append(index)
        self.by_uid_environment = defaultdict(lambda: defaultdict(list))
        for index, row in enumerate(self.rows):
            self.by_uid_environment[row["uid"]][row["environment"]].append(index)
        self.uids = sorted(self.by_uid)
        ordered = sorted(
            self.uids,
            key=lambda uid: hashlib.sha256(f"donor:{seed}:{uid}".encode()).hexdigest(),
        )
        self.donors = {
            uid: ordered[(index + 1) % len(ordered)]
            for index, uid in enumerate(ordered)
        } if ordered else {}
        self._static: dict[tuple[str, str], dict] = {}
        self._graphs: dict[tuple[str, str, int], dict] = {}
        self._sources = {row["uid"]: row for row in manifest["splits"][split]}

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve(self, row: dict, field: str) -> Path:
        source_root = row.get("source_root", "")
        return self.root / source_root / row[field]

    def _load_static(self, row: dict) -> dict:
        key = (row["uid"], row["environment"])
        if key not in self._static:
            with np.load(self._resolve(row, "sample"), allow_pickle=False) as data:
                self._static[key] = {
                    "dino": torch.from_numpy(data["dino_features"].astype(np.float32)),
                    "dino_valid": torch.from_numpy(data["dino_valid"].astype(bool)),
                }
            metadata = json.loads(self._resolve(row, "metadata").read_text())
            self._static[key].update({
                "dt": float(metadata["time"]["time_step_s"]),
                "gravity": torch.tensor(
                    metadata["force"]["gravity_m_s2"], dtype=torch.float32,
                ),
                "floor_z": float(metadata["coordinate_system"]["floor_z_m"]),
            })
        return self._static[key]

    def _graph(self, row: dict, reference: torch.Tensor, mask: torch.Tensor) -> dict:
        key = (row["uid"], row["environment"], row["rollout"])
        if key not in self._graphs:
            self._graphs[key] = build_mutual_knn_graph(
                reference, mask, candidate_k=12, max_neighbours=8,
            )
        return self._graphs[key]

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        with np.load(self._resolve(row, "sample"), allow_pickle=False) as data:
            positions = torch.from_numpy(
                data["trajectory_positions_m"][row["rollout"]].astype(np.float32)
            )
            active = torch.from_numpy(
                data["point_active"][row["rollout"]].astype(bool)
            )
        static = self._load_static(row)
        donor = (
            self._load_static(self.rows[self.by_uid[self.donors[row["uid"]]][0]])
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
        planes = row.get("boundary_planes")
        if planes is None:
            boundary_point = torch.tensor([[0.0, 0.0, static["floor_z"]]])
            boundary_normal = torch.tensor([[0.0, 0.0, 1.0]])
        else:
            boundary_point = torch.tensor([plane["point"] for plane in planes], dtype=torch.float32)
            boundary_normal = torch.tensor([plane["normal"] for plane in planes], dtype=torch.float32)
        return {
            "uid": row["uid"],
            "episode_id": row["episode_id"],
            "family": row["family"],
            "panel": "impulse",
            "environment": row["environment"],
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
            "boundary_point": boundary_point,
            "boundary_normal": boundary_normal,
            "boundary_velocity": torch.zeros_like(boundary_point),
            "boundary_mask": torch.ones(len(boundary_point), dtype=torch.bool),
            **graph,
        }
