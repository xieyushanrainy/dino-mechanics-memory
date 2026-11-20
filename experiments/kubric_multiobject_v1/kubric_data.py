"""Single-object Kubric loader producing batches the existing trunk can consume.

SCOPE, DELIBERATELY NARROW
This is the prerequisite for the two probes the design analysis put ahead of the
multi-object build: the observation-budget sweep and a fair per-point DINO test.
It therefore loads ONE object per sample and treats the rest of the scene as
absent, exactly as the current architecture assumes. Multi-object contact is a
later, separate change.

That choice is not a limitation of the probes. Both ask whether a given input
helps a single object's rotation prediction; neither needs the neighbours
modelled, and holding the architecture fixed is what makes the comparison clean.

SPLITS ARE BY ASSET, NOT BY SCENE
Each Google Scanned Objects asset appears in a median of 7 scenes, so a
scene-level split would put the same object on both sides of the boundary. Splits
are hashed from the asset id, which is stable across runs and independent of file
order. A sealed test fraction is reserved and refused by default, matching the
discipline the rest of this project runs on.

WHAT IS SYNTHESISED, AND WHAT IS EXACT
* Rotation and COM targets come from the simulator's own quaternions and
  positions -- no Kabsch, so no SVD in the target path.
* The floor is synthesised as one plane at z=0 (measured minimum z over the
  dataset is 0.008). MOVi-C has no walls, so there is a single boundary.
* dt is 0.0841 s, inferred from free-fall acceleration and consistent across
  scenes.
* The 8-neighbour graph is rebuilt per object from `coords_local`, because the
  stored `edge_index` indexes the whole 2048-point scene.
"""
from __future__ import annotations

import glob
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

# Inferred from free fall: median vertical acceleration of airborne objects
# against -9.81 m/s^2. Consistent across scenes to three decimals.
KUBRIC_DT = 0.0841
FLOOR_Z = 0.0
NEIGHBOURS = 8
# The trunk pads to a fixed point count; Kubric objects are 85-1362 points.
MAX_POINTS = 2048


def asset_split(asset: str, test_fraction: float = 0.15,
                validation_fraction: float = 0.15) -> str:
    """Stable split from a hash of the asset id, independent of file order."""
    digest = hashlib.sha256(asset.encode()).hexdigest()
    value = int(digest[:8], 16) / 0xFFFFFFFF
    if value < test_fraction:
        return "test"
    if value < test_fraction + validation_fraction:
        return "validation"
    return "train"


@dataclass
class KubricRow:
    path: str
    object_index: int
    asset: str
    scene: str
    points: int


def index_dataset(root: str, split: str, min_points: int = 96,
                  collision_free_only: bool = False) -> list[KubricRow]:
    """Enumerate (scene, object) pairs belonging to one split."""
    rows = []
    for path in sorted(glob.glob(f"{root}/*.h5")):
        with h5py.File(path) as handle:
            meta = json.loads(handle.attrs["metadata_json"])
            oid = handle["object_id"][:]
            assets = [a.decode() if isinstance(a, bytes) else str(a)
                      for a in handle["object_asset_id"][:]]
            world = handle["coords_world"][:] if collision_free_only else None
        for index, asset in enumerate(assets):
            count = int((oid == index).sum())
            if count < min_points or asset_split(asset) != split:
                continue
            if collision_free_only and not _is_collision_free(world, oid, index):
                continue
            rows.append(KubricRow(path, index, asset, meta["scene_id"], count))
    return rows


def _is_collision_free(world: np.ndarray, oid: np.ndarray, index: int,
                       fraction: float = 0.10) -> bool:
    own = world[:, oid == index]
    radius = max(float(np.linalg.norm(own[0] - own[0].mean(0), axis=-1).max()), 1e-6)
    for other in np.unique(oid):
        if other < 0 or int(other) == index:
            continue
        theirs = world[:, oid == other]
        for frame in range(world.shape[0]):
            gap = np.linalg.norm(
                own[frame][:, None] - theirs[frame][None], axis=-1,
            ).min()
            if gap < fraction * radius:
                return False
    return True


def _neighbour_graph(points: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """k-nearest neighbours within the object, on the rest shape."""
    distance = np.linalg.norm(points[:count, None] - points[None, :count], axis=-1)
    np.fill_diagonal(distance, np.inf)
    k = min(NEIGHBOURS, max(count - 1, 1))
    order = np.argsort(distance, axis=1)[:, :k]
    indices = np.zeros((MAX_POINTS, NEIGHBOURS), dtype=np.int64)
    mask = np.zeros((MAX_POINTS, NEIGHBOURS), dtype=bool)
    indices[:count, :k] = order
    mask[:count, :k] = True
    return indices, mask


def load_sample(row: KubricRow, observed_frames: int = 2,
                predict_from: int = 8) -> dict:
    """One training sample for the trunk, from one object of one scene.

    The last observed frame is always `predict_from - 1` and the target is always
    frames `predict_from ..` — so varying `observed_frames` changes ONLY how much
    history is supplied, never the horizon or the gap to it. Without that, a
    longer observation would also mean a shorter and easier target window, and the
    observation-budget sweep would measure two things at once.

    At observed_frames=2 the x0/x1 pair is frames (predict_from-2, predict_from-1),
    reproducing the contract the current model was built against.
    """
    if observed_frames < 2:
        raise ValueError("at least two frames are needed for a velocity estimate")
    if observed_frames > predict_from:
        raise ValueError(
            f"observed_frames={observed_frames} exceeds predict_from={predict_from}"
        )
    with h5py.File(row.path) as handle:
        oid = handle["object_id"][:]
        select = oid == row.object_index
        world = handle["coords_world"][:, select]          # [T, n, 3]
        local = handle["coords_local"][select]             # [n, 3]
        dino = handle["dino_isolated"][select].astype(np.float32)
        dino_ok = handle["dino_isolated_mask"][select]
        quaternion = handle["object_quaternions_wxyz"][:, row.object_index]
        position = handle["object_positions"][:, row.object_index]

    frames, count, _ = world.shape
    first = predict_from - observed_frames
    horizon = frames - predict_from
    if horizon < 2:
        raise ValueError(f"predict_from={predict_from} leaves no horizon")

    def pad_points(array, fill=0.0):
        out = np.full((MAX_POINTS, *array.shape[1:]), fill, dtype=np.float32)
        out[:count] = array
        return out

    def pad_sequence(array):
        out = np.zeros((array.shape[0], MAX_POINTS, array.shape[2]), dtype=np.float32)
        out[:, :count] = array
        return out

    point_mask = np.zeros(MAX_POINTS, dtype=bool)
    point_mask[:count] = True
    # The rest shape is the object-local cloud, centred the way the trunk expects.
    reference = pad_points(local)
    history = pad_sequence(world[first:predict_from])      # [k, P, 3]
    target = pad_sequence(world[predict_from:])            # [H, P, 3]
    target_mask = np.tile(point_mask, (horizon, 1))
    indices, neighbour_mask = _neighbour_graph(local, count)
    edge_vectors = np.zeros((MAX_POINTS, NEIGHBOURS, 3), dtype=np.float32)
    gathered = reference[indices]
    edge_vectors[:count] = (gathered - reference[:, None])[:count]
    edge_lengths = np.linalg.norm(edge_vectors, axis=-1)

    sample = {
        "asset": row.asset,
        "scene": row.scene,
        "object_index": row.object_index,
        "family": "rigid",
        "x0": torch.from_numpy(history[-2]),
        "x1": torch.from_numpy(history[-1]),
        # Frames before the last two, for the observation-budget sweep. Empty at
        # observed_frames=2, so the base contract is untouched.
        "history": torch.from_numpy(history[:-2]),
        "target": torch.from_numpy(target),
        "input_mask": torch.from_numpy(point_mask),
        "target_mask": torch.from_numpy(target_mask),
        "reference": torch.from_numpy(reference),
        "dino": torch.from_numpy(pad_points(dino)),
        "dino_valid": torch.from_numpy(
            np.pad(dino_ok, (0, MAX_POINTS - count)).astype(bool)
        ),
        "dt": torch.tensor(KUBRIC_DT, dtype=torch.float32),
        "gravity": torch.tensor([0.0, 0.0, -9.81], dtype=torch.float32),
        "floor_z": torch.tensor(FLOOR_Z, dtype=torch.float32),
        "neighbour_indices": torch.from_numpy(indices),
        "neighbour_mask": torch.from_numpy(neighbour_mask),
        "rest_edge_vectors": torch.from_numpy(edge_vectors),
        "rest_edge_lengths": torch.from_numpy(edge_lengths.astype(np.float32)),
        # Exact simulator pose, so rotation targets need no Kabsch.
        "true_quaternion": torch.from_numpy(quaternion[predict_from:].copy()),
        "true_position": torch.from_numpy(position[predict_from:].copy()),
        "observed_quaternion": torch.from_numpy(
            quaternion[first:predict_from].copy()
        ),
    }
    # One floor plane. MOVi-C has no walls, so the boundary set has a single entry.
    sample["boundary_point"] = torch.tensor([[0.0, 0.0, FLOOR_Z]])
    sample["boundary_normal"] = torch.tensor([[0.0, 0.0, 1.0]])
    sample["boundary_velocity"] = torch.zeros(1, 3)
    sample["boundary_mask"] = torch.ones(1, dtype=torch.bool)
    return sample


class KubricObjects:
    """Indexable single-object dataset over one split."""

    def __init__(self, root: str, split: str, observed_frames: int = 2,
                 predict_from: int = 8, collision_free_only: bool = False,
                 allow_sealed_test: bool = False, limit: int = 0):
        if split == "test" and not allow_sealed_test:
            raise ValueError(
                "sealed test loading requires allow_sealed_test=True; this "
                "project holds the test split back from training and selection"
            )
        self.rows = index_dataset(root, split, collision_free_only=collision_free_only)
        if limit:
            stride = max(len(self.rows) // limit, 1)
            self.rows = self.rows[::stride][:limit]
        self.observed_frames = int(observed_frames)
        self.predict_from = int(predict_from)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return load_sample(
            self.rows[index], self.observed_frames, self.predict_from,
        )

    @property
    def assets(self) -> set[str]:
        return {row.asset for row in self.rows}


def quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """wxyz -> row-vector rotation matrix, matching this project's convention.

    The project composes as `p' = p @ R`, so this returns the transpose of the
    usual column-vector form.
    """
    w, x, y, z = quaternion.unbind(-1)
    matrix = torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
        2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
        2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y),
    ), -1)
    return matrix.reshape(*quaternion.shape[:-1], 3, 3)
