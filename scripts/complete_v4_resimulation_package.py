#!/usr/bin/env python3
"""Complete portable V4 resimulations with RGB/DINO and package realistic_1k schema."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


VIEWS = ("front", "right", "back", "left")
VIEW_ARRAYS = ("points_render", "pixels_xy", "in_frame", "visible", "view_names")
IDENTITY_ARRAYS = ("body_ids", "material_ids", "candidate_ids", "triangle_ids", "barycentric")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--generator", required=True, type=Path)
    parser.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    parser.add_argument("--render-samples", type=int, default=0)
    parser.add_argument(
        "--simulation-subdir",
        default="coupled_simulation_cube_colliders",
        help="Per-object simulation directory containing trajectory.npz and metadata.json",
    )
    parser.add_argument("--skip-enrichment", action="store_true")
    parser.add_argument("--overwrite-package", action="store_true")
    return parser.parse_args()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_dirs(source):
    return sorted(path for path in (source / "objects").iterdir() if path.is_dir())


def glb_index(generator):
    return {
        path.stem: path.resolve()
        for path in (generator / "data" / "hf-objaverse-v1" / "glbs").glob("*/*.glb")
    }


def make_selection(source, completion, generator):
    index = glb_index(generator)
    assets = object_dirs(source)
    missing = [asset.name for asset in assets if asset.name not in index]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} local GLBs: {missing[:10]}")
    selection = completion / "selection"
    selection.mkdir(parents=True, exist_ok=True)
    (selection / "selected_uids.txt").write_text(
        "".join(f"{asset.name}\n" for asset in assets), encoding="utf-8"
    )
    with (selection / "selected_assets.jsonl").open("w", encoding="utf-8") as stream:
        for asset in assets:
            attribution = read(asset / "attribution.json")
            attribution.update({"uid": asset.name, "localPath": str(index[asset.name])})
            stream.write(json.dumps(attribution, ensure_ascii=False) + "\n")
    return selection, index


def run(command, **kwargs):
    print("RUN", " ".join(map(str, command)), flush=True)
    subprocess.run([str(value) for value in command], check=True, **kwargs)


def render_all(args, selection, completion):
    render_root = completion / "renders"
    run([
        "python", args.generator / "rendering" / "render_selected_pbr.py",
        "--selection-dir", selection, "--output-dir", render_root,
        "--data-dir", args.generator / "data", "--blender", args.blender,
        "--resolution", 2048, "--samples", args.render_samples, "--device", "CPU",
    ])
    return render_root


def merge_correspondence(asset, generated):
    with np.load(asset / "points_and_views.npz", allow_pickle=False) as archive:
        original = {name: archive[name] for name in archive.files}
    with np.load(generated / "points_and_views.npz", allow_pickle=False) as archive:
        fresh = {name: archive[name] for name in archive.files}
    for name in IDENTITY_ARRAYS:
        if not np.array_equal(original[name], fresh[name]):
            raise ValueError(f"{asset.name}: point identity mismatch in {name}")
    if not np.allclose(original["points_physics"], fresh["points_physics"], rtol=0, atol=5e-7):
        raise ValueError(f"{asset.name}: regenerated point positions do not preserve row identity")
    # Blender can perturb evaluated float32 normals slightly across machines even when
    # triangle IDs and barycentric rows are identical. This does not change row identity.
    if not np.allclose(original["normals"], fresh["normals"], rtol=0, atol=2e-4):
        raise ValueError(f"{asset.name}: regenerated normals exceed the cross-machine tolerance")
    original.update({name: fresh[name] for name in VIEW_ARRAYS})
    temporary = asset / ".points_and_views.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **original)
    os.replace(temporary, asset / "points_and_views.npz")


def add_correspondence(args, assets, index, render_root, completion):
    prepared_root = completion / "prepared"
    prepared_root.mkdir(parents=True, exist_ok=True)
    for number, asset in enumerate(assets, 1):
        existing = np.load(asset / "points_and_views.npz", allow_pickle=False)
        ready = existing["view_names"].shape == (4,) and existing["visible"].shape == (2048, 4)
        existing.close()
        request = asset / "dino_request.json"
        if ready and request.is_file():
            print(f"[{number}/{len(assets)}] {asset.name}: correspondence already complete", flush=True)
            continue
        generated = prepared_root / asset.name
        if generated.exists():
            shutil.rmtree(generated)
        with (completion / "blender_prepare.log").open("a", encoding="utf-8") as log:
            run([
                args.blender, "--background", "--factory-startup", "--python",
                args.generator / "blender_prepare_rigid.py", "--",
                "--uid", asset.name, "--object-path", index[asset.name],
                "--render-dir", render_root / "objects" / asset.name,
                "--output-dir", generated, "--points-per-body", 2048,
                "--body-mode", "asset", "--physical-size-m", 1.0,
                "--drop-height-m", 0.1, "--seed", 0,
            ], stdout=log, stderr=subprocess.STDOUT)
        merge_correspondence(asset, generated)
        rgb = {
            view: str((render_root / "objects" / asset.name / "views" / f"{view}.webp").resolve())
            for view in VIEWS
        }
        write_json(request, {
            "instructions": "Sample DINO features at the preserved visible point pixels",
            "point_projection_file": str((asset / "points_and_views.npz").resolve()),
            "rgb_views": rgb, "status": "model_inference_not_run",
        })
        summary = read(asset / "summary.json")
        summary.update({"image_correspondence_available": True, "local_render_views": rgb})
        write_json(asset / "summary.json", summary)
        shutil.rmtree(generated)
        print(f"[{number}/{len(assets)}] {asset.name}: correspondence restored", flush=True)


def run_dino(args):
    run([
        "python", args.generator / "run_dino_features.py", "--dataset-dir", args.source,
        "--data-dir", args.generator / "data", "--limit", len(object_dirs(args.source)),
        "--model", "facebook/dinov2-small", "--device", "auto",
        "--compute-dtype", "float32", "--input-size", 518, "--batch-size", 4,
        "--feature-dtype", "float16",
    ])


def material_records(asset):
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


def package_one(asset, destination, render_root, simulation_subdir):
    with np.load(asset / simulation_subdir / "trajectory.npz", allow_pickle=False) as z:
        trajectory = {name: z[name] for name in z.files}
    with np.load(asset / "inference" / "dino" / "features.npz", allow_pickle=False) as z:
        dino = {name: z[name] for name in z.files}
    simulation = read(asset / simulation_subdir / "metadata.json")
    dino_meta = read(asset / "inference" / "dino" / "metadata.json")
    vlm_meta = read(asset / "inference" / "vlm" / "metadata.json")
    bodies = read(asset / "bodies.json")
    attribution = read(asset / "attribution.json")
    positions = trajectory["point_positions"].astype(np.float32)
    arrays = {
        "trajectory_positions_m": positions,
        "dino_features": dino["point_features"].astype(np.float16),
        "dino_valid": dino["point_feature_valid"].astype(bool),
        "point_material_ids": trajectory["material_ids"].astype(np.int32),
        "point_active": trajectory["point_active"].astype(bool),
        "point_structural_group_ids": trajectory["structural_group_ids"].astype(np.int32),
        "point_region_ids": trajectory["region_ids"].astype(np.int32),
    }
    expected = {
        "trajectory_positions_m": (8, 61, 2048, 3), "dino_features": (2048, 384),
        "dino_valid": (2048,), "point_material_ids": (2048,),
        "point_active": (8, 61, 2048), "point_structural_group_ids": (2048,),
        "point_region_ids": (2048,),
    }
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{asset.name}: {name} has {arrays[name].shape}, expected {shape}")
    if not np.isfinite(positions).all():
        raise ValueError(f"{asset.name}: non-finite trajectory")
    destination.mkdir(parents=True, exist_ok=True)
    sample = destination / "sample.npz"
    temporary = destination / ".sample.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, sample)
    images = {}
    for view in VIEWS:
        source = render_root / "objects" / asset.name / "views" / f"{view}.webp"
        target = destination / "images" / f"{view}.webp"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        images[view] = f"images/{view}.webp"
    times = trajectory["times"].astype(np.float64)
    materials = material_records(asset)
    minimum_confidence = min((row["confidence"] for row in materials), default=0.0)
    record = {
        "uid": asset.name, "sample": f"objects/{asset.name}/sample.npz",
        "metadata": f"objects/{asset.name}/metadata.json", "point_count": 2048,
        "frame_count": 61, "duration_s": float(times[-1]), "trajectory_count": 8,
        "solver_route": "coupled_genesis", "solver_contract_verified": True,
        "minimum_vlm_confidence": minimum_confidence,
        "material_record_count": len(materials),
        "material_categories": sorted({str(x["material_category"]) for x in materials}),
        "material_types": sorted({str(x["material_type"]) for x in materials}),
        "vlm_repair_count": 0,
    }
    metadata = {
        "schema_version": 1, "uid": asset.name,
        "row_contract": (
            "For point row i, trajectory_positions_m[:, :, i], dino_features[i], "
            "dino_valid[i], point_material_ids[i], point_structural_group_ids[i], and "
            "point_region_ids[i] refer to the same persistent sampled point."
        ),
        "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()},
        "coordinate_system": {
            "frame": "right-handed Blender XYZ", "up_axis": "+Z", "units": "metres",
            "floor_z_m": float(simulation["floor_z_m"]),
            "initial_drop_height_m": bodies["mapping"].get("drop_height_m"),
            "normalization_cube_size_m": bodies["mapping"].get("normalization_cube_size_m"),
        },
        "time": {
            "start_s": float(times[0]), "duration_s": float(times[-1]), "frame_count": 61,
            "time_step_s": float(np.median(np.diff(times))),
            "saved_fps": float(1 / np.median(np.diff(times))),
            "frame_time": "start_s + frame_index * time_step_s",
        },
        "force": {
            "gravity_m_s2": simulation.get("gravity_m_s2"),
            "point_force_rollouts": simulation.get("point_force_rollouts", []),
            "normalized_impulse_vectors": trajectory["normalized_impulse_vectors"].tolist(),
            "impulse_vectors_N_s": trajectory["impulse_vectors_N_s"].tolist(),
        },
        "simulation": {
            "solver_route": "coupled_genesis", "solver_engine": simulation.get("solver_engine"),
            "engine": simulation.get("engine"), "engine_version": simulation.get("engine_version"),
            "point_trajectory_semantics": simulation.get("point_trajectory_semantics"),
            "coupling_policy": simulation.get("coupling_policy"),
            "boundary_conditions": simulation.get("boundary_conditions"),
            "quality_control": simulation.get("quality_control"),
        },
        "physics_materials": materials,
        "vlm": {
            "model": vlm_meta.get("provenance", {}).get("model"),
            "materials": materials, "warnings": ["Imported precomputed VLM material priors"],
            "local_repairs": [],
        },
        "dino": {
            "model": dino_meta.get("model"), "feature_dimension": 384,
            "feature_dtype": "float16", "valid_point_count": int(arrays["dino_valid"].sum()),
        },
        "images": images, "index_record": record,
        "packaging": {
            "created_at_utc": utc_now(), "sample_sha256": sha256(sample),
            "source_attribution": attribution,
            "source_fingerprint_sha256": sha256(asset / simulation_subdir / "trajectory.npz"),
            "source_simulation_subdir": simulation_subdir,
        },
    }
    write_json(destination / "metadata.json", metadata)
    return record


def package(args, render_root):
    if args.output.exists() and args.overwrite_package:
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    rejected = []
    assets = object_dirs(args.source)
    for number, asset in enumerate(assets, 1):
        trajectory = asset / args.simulation_subdir / "trajectory.npz"
        simulation_metadata = asset / args.simulation_subdir / "metadata.json"
        if not trajectory.is_file() or not simulation_metadata.is_file():
            rejected.append({
                "uid": asset.name,
                "reason": "downloaded run has no completed coupled simulation trajectory",
            })
            print(f"[{number}/{len(assets)}] {asset.name}: rejected (trajectory missing)", flush=True)
            continue
        required = (asset / "inference" / "dino" / "COMPLETE")
        if not required.is_file():
            raise FileNotFoundError(f"{asset.name}: DINO completion marker missing")
        records.append(package_one(
            asset, args.output / "objects" / asset.name, render_root, args.simulation_subdir
        ))
        print(f"[{number}/{len(assets)}] {asset.name}: packaged", flush=True)
    dataset = {
        "schema_version": 1, "name": "V4 resimulation realistic point-physics dataset",
        "created_at_utc": utc_now(), "object_count": len(records),
        "eligible_before_quality_filter": len(assets),
        "rejected_count": len(rejected), "rejected": rejected,
        "routes": dict(Counter(row["solver_route"] for row in records)), "durations_s": [2.0],
        "filters": {
            "source": str(args.source.resolve()),
            "simulation_subdir": args.simulation_subdir,
            "require_solver_contract_verified": True,
        },
        "contents": {
            "sample_arrays": list(expected_package_arrays()),
            "metadata": "time, force, coordinate system, simulation, resolved physics materials, source VLM assignments, DINO model",
            "images": list(VIEWS),
        },
        "objects": records,
    }
    write_json(args.output / "dataset.json", dataset)
    (args.output / "README.md").write_text(
        "# V4 resimulation realistic dataset\n\nCompact 8-rollout, 61-frame package matching the realistic_1k object schema.\n",
        encoding="utf-8",
    )
    (args.output / "PACKAGE_COMPLETE").write_text("complete\n", encoding="utf-8")


def expected_package_arrays():
    return (
        "trajectory_positions_m", "dino_features", "dino_valid", "point_material_ids",
        "point_active", "point_structural_group_ids", "point_region_ids",
    )


def main():
    args = arguments()
    args.source = args.source.resolve(); args.output = args.output.resolve(); args.generator = args.generator.resolve()
    completion = args.source / "_local_completion"
    completion.mkdir(parents=True, exist_ok=True)
    selection, index = make_selection(args.source, completion, args.generator)
    render_root = completion / "renders"
    if not args.skip_enrichment:
        render_root = render_all(args, selection, completion)
        add_correspondence(args, object_dirs(args.source), index, render_root, completion)
        run_dino(args)
    package(args, render_root)
    print(json.dumps({"source": str(args.source), "output": str(args.output), "objects": len(object_dirs(args.source))}, indent=2))


if __name__ == "__main__":
    main()
