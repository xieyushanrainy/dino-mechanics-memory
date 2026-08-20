#!/usr/bin/env python3
"""Restore the re-simulated floor-only objects into the portable package.

The previously quarantined objects already hold the compatible RGB and DINO
features.  This replaces only their simulation-derived arrays and metadata
with the corrected floor-only trajectories, then restores the full index.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


BASE = Path("/Users/yushanxie/workspace/cgvi/term3/dino-mechanics-memory/new_datasets")
RAW = BASE / "v4_resimulation_runs_150_floor_only"
PACKAGE = BASE / "v4_resimulation_runs_150_floor_only_packaged"
QUARANTINE = BASE / "v4_resimulation_runs_150_floor_only_packaged_invalid_collapse"
SIMULATION_SUBDIR = "coupled_simulation_floor_only"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def material_records(asset: Path):
    scene = read(asset / "coupled_scene" / "coupled_scene.json")
    records = []
    for region in scene.get("regions", []):
        source = region.get("source_vlm_material", {})
        records.append({
            "material_id": int(region["region_id"]),
            "semantic_part": region.get("semantic_label"),
            "material_category": region.get("material_category"),
            "material_type": region.get("material_type"),
            "simulation_model": region.get("simulation_model"),
            "solver_model": region.get("solver_model"),
            "confidence": float(region.get("vlm_confidence", source.get("confidence", 0))),
            "parameters": region.get("parameters", {}).get("recorded_si", {}),
        })
    return records


def restore_one(uid: str):
    source = RAW / "objects" / uid
    prior = QUARANTINE / "objects" / uid
    target = PACKAGE / "objects" / uid
    trajectory_path = source / SIMULATION_SUBDIR / "trajectory.npz"
    simulation = read(source / SIMULATION_SUBDIR / "metadata.json")
    prior_metadata = read(prior / "metadata.json")
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing package object: {target}")
    if not trajectory_path.is_file() or not prior.is_dir():
        raise FileNotFoundError(uid)

    shutil.copytree(prior, target)
    with np.load(target / "sample.npz", allow_pickle=False) as archive:
        sample = {name: archive[name] for name in archive.files}
    with np.load(trajectory_path, allow_pickle=False) as archive:
        trajectory = {name: archive[name] for name in archive.files}
    replacements = {
        "trajectory_positions_m": trajectory["point_positions"].astype(np.float32),
        "point_material_ids": trajectory["material_ids"].astype(np.int32),
        "point_active": trajectory["point_active"].astype(bool),
        "point_structural_group_ids": trajectory["structural_group_ids"].astype(np.int32),
        "point_region_ids": trajectory["region_ids"].astype(np.int32),
    }
    expected = {
        "trajectory_positions_m": (8, 61, 2048, 3), "point_material_ids": (2048,),
        "point_active": (8, 61, 2048), "point_structural_group_ids": (2048,),
        "point_region_ids": (2048,),
    }
    for name, value in replacements.items():
        if value.shape != expected[name]:
            raise ValueError(f"{uid}: {name} has {value.shape}, expected {expected[name]}")
    if not np.isfinite(replacements["trajectory_positions_m"]).all():
        raise ValueError(f"{uid}: corrected trajectory is non-finite")
    for name in ("point_material_ids", "point_structural_group_ids", "point_region_ids"):
        if not np.array_equal(sample[name], replacements[name]):
            raise ValueError(f"{uid}: {name} no longer matches preserved DINO row identity")
    sample.update(replacements)
    temporary = target / ".sample.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **sample)
    os.replace(temporary, target / "sample.npz")

    times = trajectory["times"].astype(np.float64)
    materials = material_records(source)
    record = prior_metadata["index_record"]
    record.update({
        "uid": uid, "sample": f"objects/{uid}/sample.npz", "metadata": f"objects/{uid}/metadata.json",
        "point_count": 2048, "frame_count": 61, "duration_s": float(times[-1]), "trajectory_count": 8,
        "minimum_vlm_confidence": min((row["confidence"] for row in materials), default=0.0),
        "material_record_count": len(materials),
        "material_categories": sorted({str(row["material_category"]) for row in materials}),
        "material_types": sorted({str(row["material_type"]) for row in materials}),
    })
    metadata = prior_metadata
    metadata["arrays"] = {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in sample.items()}
    metadata["coordinate_system"].update({"floor_z_m": float(simulation["floor_z_m"])})
    metadata["time"] = {
        "start_s": float(times[0]), "duration_s": float(times[-1]), "frame_count": 61,
        "time_step_s": float(np.median(np.diff(times))), "saved_fps": float(1 / np.median(np.diff(times))),
        "frame_time": "start_s + frame_index * time_step_s",
    }
    metadata["force"] = {
        "gravity_m_s2": simulation.get("gravity_m_s2"),
        "point_force_rollouts": simulation.get("point_force_rollouts", []),
        "normalized_impulse_vectors": trajectory["normalized_impulse_vectors"].tolist(),
        "impulse_vectors_N_s": trajectory["impulse_vectors_N_s"].tolist(),
    }
    metadata["simulation"] = {
        "solver_route": "coupled_genesis", "solver_engine": simulation.get("solver_engine"),
        "engine": simulation.get("engine"), "engine_version": simulation.get("engine_version"),
        "point_trajectory_semantics": simulation.get("point_trajectory_semantics"),
        "coupling_policy": simulation.get("coupling_policy"),
        "boundary_conditions": simulation.get("boundary_conditions"),
        "quality_control": simulation.get("quality_control"),
    }
    metadata["physics_materials"] = materials
    metadata["vlm"]["materials"] = materials
    metadata["index_record"] = record
    metadata["packaging"].update({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_sha256": sha256(target / "sample.npz"),
        "source_attribution": read(source / "attribution.json"),
        "source_fingerprint_sha256": sha256(trajectory_path),
        "source_simulation_subdir": SIMULATION_SUBDIR,
    })
    write_json(target / "metadata.json", metadata)
    return record


def main():
    restored = [row["uid"] for row in read(QUARANTINE / "invalid.json")["objects"]]
    records = [restore_one(uid) for uid in restored]
    dataset = read(PACKAGE / "dataset.json")
    existing = {row["uid"]: row for row in dataset["objects"]}
    existing.update({row["uid"]: row for row in records})
    dataset["objects"] = [existing[uid] for uid in sorted(existing)]
    dataset["object_count"] = len(dataset["objects"])
    dataset["eligible_before_quality_filter"] = len([p for p in (RAW / "objects").iterdir() if p.is_dir()])
    dataset["rejected"] = [
        {"uid": uid, "reason": "downloaded run has no completed coupled simulation trajectory"}
        for uid in sorted(p.name for p in (RAW / "objects").iterdir() if p.is_dir() and not (p / SIMULATION_SUBDIR / "trajectory.npz").is_file())
    ]
    dataset["rejected_count"] = len(dataset["rejected"])
    dataset["filters"]["source"] = str(RAW.resolve())
    dataset["filters"]["simulation_subdir"] = SIMULATION_SUBDIR
    dataset["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(PACKAGE / "dataset.json", dataset)
    print(json.dumps({"restored": len(records), "object_count": dataset["object_count"], "rejected": dataset["rejected_count"]}, indent=2))


if __name__ == "__main__":
    main()
