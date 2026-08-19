import hashlib
import json
from collections import Counter

import numpy as np
import pytest
import torch

from dino_mechanics_memory.data import dataset, load_manifest
from dino_mechanics_memory.trajectory_dataset import MODEL_INPUT_KEYS
from dino_mechanics_memory.trajectory_dataset import UIDBalancedSampler


def write_fixture(tmp_path):
    root = tmp_path / "realistic"
    rows = []
    for index, cohort in enumerate(("soft_inclusive", "rigid_only")):
        uid = f"uid{index}"
        folder = root / "objects" / uid
        folder.mkdir(parents=True)
        positions = np.zeros((2, 61, 16, 3), dtype=np.float32)
        positions[..., 0] = np.arange(16, dtype=np.float32) / 16
        positions[:, :, :, 2] = np.linspace(.5, 0, 61)[None, :, None]
        active = np.ones((2, 61, 16), dtype=bool)
        np.savez(
            folder / "sample.npz",
            trajectory_positions_m=positions,
            point_active=active,
            dino_features=np.ones((16, 384), dtype=np.float16),
            dino_valid=np.ones(16, dtype=bool),
        )
        (folder / "metadata.json").write_text(json.dumps({
            "time": {"time_step_s": 1 / 30},
            "force": {"gravity_m_s2": [0, 0, -9.81]},
            "coordinate_system": {"floor_z_m": 0},
        }))
        rows.append({
            "uid": uid, "cohort": cohort,
            "sample": f"objects/{uid}/sample.npz",
            "metadata": f"objects/{uid}/metadata.json",
            "trajectory_count": 2,
        })
    manifest = {
        "schema_version": 1,
        "name": "dmm_external_force_v1",
        "splits": {"train": rows, "validation": [], "test": []},
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["manifest_content_sha256"] = hashlib.sha256(encoded).hexdigest()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return root, path


def test_realistic_impulse_adapter_emits_unchanged_contract(tmp_path):
    root, path = write_fixture(tmp_path)
    manifest = load_manifest(path)
    adapted = dataset(
        root, manifest, "train", families=("rigid", "soft_body"), seed=42,
    )
    assert len(adapted) == 4
    assert adapted.uids == ["uid0", "uid1"]
    sample = adapted[0]
    assert sample["x0"].shape == (16, 3)
    assert sample["x1"].shape == (16, 3)
    assert sample["target"].shape == (59, 16, 3)
    assert sample["target_mask"].shape == (59, 16)
    assert sample["dino"].shape == (16, 384)
    assert set(MODEL_INPUT_KEYS) <= sample.keys()


def test_realistic_manifest_hash_and_sealed_test(tmp_path):
    root, path = write_fixture(tmp_path)
    manifest = load_manifest(path)
    with pytest.raises(ValueError, match="sealed test"):
        dataset(root, manifest, "test")
    payload = json.loads(path.read_text())
    payload["name"] = "tampered"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_manifest(path)


def test_uid_proportional_sampler_visits_every_uid_once_per_full_cycle():
    class FakeDataset:
        uids = ["soft0", "soft1", "rigid0"]
        by_uid = {"soft0": [0, 1], "soft1": [2, 3], "rigid0": [4, 5]}
        rows = [
            {"family": "soft_body"}, {"family": "soft_body"},
            {"family": "soft_body"}, {"family": "soft_body"},
            {"family": "rigid"}, {"family": "rigid"},
        ]

    sampler = UIDBalancedSampler(
        FakeDataset(), draws_per_epoch=3, seed=42, family_balanced=False,
    )
    indices = list(iter(sampler))
    selected = {
        uid for uid, episodes in FakeDataset.by_uid.items()
        if any(index in episodes for index in indices)
    }
    assert selected == set(FakeDataset.uids)


def test_multiboundary_manifest_resolves_roots_and_planes(tmp_path):
    base = tmp_path / "datasets"
    environments = {}
    for environment, plane_count in (("floor", 1), ("box", 6)):
        folder = base / environment / "objects" / "uid0"
        folder.mkdir(parents=True)
        positions = np.zeros((8, 61, 16, 3), dtype=np.float32)
        positions[..., 0] = np.arange(16, dtype=np.float32) / 32
        positions[..., 2] = 0.5
        np.savez(
            folder / "sample.npz", trajectory_positions_m=positions,
            point_active=np.ones((8, 61, 16), dtype=bool),
            dino_features=np.ones((16, 384), dtype=np.float16),
            dino_valid=np.ones(16, dtype=bool),
        )
        (folder / "metadata.json").write_text(json.dumps({
            "time": {"time_step_s": 1 / 30},
            "force": {"gravity_m_s2": [0, 0, -9.81]},
            "coordinate_system": {"floor_z_m": 0},
            "dino": {"valid_point_count": 16},
        }))
        normals = [[0, 0, 1]] if environment == "floor" else [
            [0, 0, 1], [1, 0, 0], [-1, 0, 0],
            [0, 1, 0], [0, -1, 0], [0, 0, -1],
        ]
        plane_points = [[0, 0, 0]] if environment == "floor" else [
            [0, 0, 0], [-.5, 0, 0], [.5, 0, 0],
            [0, -.5, 0], [0, .5, 0], [0, 0, 1],
        ]
        environments[environment] = {
            "source_root": environment,
            "sample": "objects/uid0/sample.npz",
            "metadata": "objects/uid0/metadata.json",
            "retained_rollouts": list(range(8)),
            "boundary_planes": [
                {"point": point, "normal": normal}
                for point, normal in zip(plane_points[:plane_count], normals[:plane_count])
            ],
        }
    row = {"uid": "uid0", "cohort": "rigid_only", "environments": environments}
    manifest = {
        "name": "dmm_rigid_multiboundary_v2",
        "splits": {"train": [row], "validation": [], "test": []},
    }
    adapted = dataset(base, manifest, "train", families=("rigid",), seed=42)
    assert len(adapted) == 16
    assert adapted[0]["boundary_point"].shape == (6, 3) or adapted[0]["boundary_point"].shape == (1, 3)
    samples = {adapted[index]["environment"]: adapted[index] for index in (0, 8)}
    assert samples["floor"]["boundary_normal"].shape == (1, 3)
    assert samples["box"]["boundary_normal"].shape == (6, 3)
    assert torch.allclose(samples["box"]["boundary_normal"].sum(0), torch.zeros(3))
    centre = torch.tensor([0., 0., .5])
    signed = (
        (centre - samples["box"]["boundary_point"])
        * samples["box"]["boundary_normal"]
    ).sum(-1)
    assert torch.all(signed >= 0)


def test_multiboundary_sampler_balances_family_and_environment():
    class FakeDataset:
        uids = ["r0", "r1", "s0", "s1"]
        rows = [
            {"family": family, "environment": environment}
            for family in ("rigid", "soft_body")
            for environment in ("box", "floor")
            for _ in range(2)
        ]
        by_uid = {"r0": [0, 1], "r1": [2, 3], "s0": [4, 5], "s1": [6, 7]}
        by_uid_environment = {
            "r0": {"box": [0], "floor": [1]}, "r1": {"box": [2], "floor": [3]},
            "s0": {"box": [4], "floor": [5]}, "s1": {"box": [6], "floor": [7]},
        }

    indices = list(UIDBalancedSampler(FakeDataset(), 8, 42, family_balanced=True))
    selected = [FakeDataset.rows[index] for index in indices]
    assert Counter(row["family"] for row in selected) == {"rigid": 4, "soft_body": 4}
    assert Counter(row["environment"] for row in selected) == {"box": 4, "floor": 4}
