#!/usr/bin/env python3
"""Audit and freeze the paired floor/box rigid-path dataset.

The script reads raw payloads but never rewrites or copies them.  All split and
review artifacts are metadata-only and the legacy sealed-test payloads are not
opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


NAME = "dmm_rigid_multiboundary_v2"
SEED = "dmm-rigid-multiboundary-v2"
FILTER_VERSION = "breakup_rollout_v1"
SUPPORTED = frozenset({"rigid", "soft_solid"})
MIN_DINO = 512
MIN_CLEAN = 6


def canonical_hash(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable(uid: str, namespace: str) -> str:
    return hashlib.sha256(f"{SEED}:{namespace}:{uid}".encode()).hexdigest()


def planes(environment: str, floor_z: float) -> list[dict]:
    result = [{"name": "floor", "point": [0.0, 0.0, floor_z], "normal": [0.0, 0.0, 1.0]}]
    if environment == "box":
        result.extend([
            {"name": "x_min", "point": [-0.5, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
            {"name": "x_max", "point": [0.5, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]},
            {"name": "y_min", "point": [0.0, -0.5, 0.0], "normal": [0.0, 1.0, 0.0]},
            {"name": "y_max", "point": [0.0, 0.5, 0.0], "normal": [0.0, -1.0, 0.0]},
            {"name": "z_max", "point": [0.0, 0.0, 1.0], "normal": [0.0, 0.0, -1.0]},
        ])
    return result


def kabsch_residual(reference: np.ndarray, value: np.ndarray, radius: float) -> float:
    ref = reference - reference.mean(0)
    val = value - value.mean(0)
    u, _, vh = np.linalg.svd(ref.T @ val, full_matrices=False)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    return float(np.sqrt(np.mean(np.sum((ref @ rotation - val) ** 2, axis=1))) / radius)


def largest_component_fraction(point_count: int, edges: np.ndarray, keep: np.ndarray) -> float:
    parent = np.arange(point_count)
    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value
    for (left, right), valid in zip(edges, keep):
        if not valid:
            continue
        left, right = find(int(left)), find(int(right))
        if left != right:
            parent[right] = left
    counts = Counter(find(i) for i in range(point_count))
    return max(counts.values(), default=0) / max(point_count, 1)


def audit_rollout(
    positions: np.ndarray, active: np.ndarray, structural: np.ndarray,
    regions: np.ndarray, rigid_regions: set[int], environment: str,
) -> dict:
    valid0 = active[0] & active[1] & np.isfinite(positions[:2]).all((0, 2))
    centre = positions[0, valid0].mean(0) if valid0.any() else np.zeros(3)
    radius = float(np.linalg.norm(positions[0] - centre, axis=1)[valid0].max()) if valid0.any() else 0.0
    radius = max(radius, 1e-6)
    finite = np.isfinite(positions).all(2)
    retention = (active & finite).sum(1) / max(int(valid0.sum()), 1)
    nonfinite = int((active & ~finite).sum())
    domain_limit = 3.0 if environment == "floor" else 1.5
    out_of_domain = int((np.abs(positions) > domain_limit).any(2)[active & finite].sum())

    graph_min = 1.0
    persistent_graph_cut = False
    group_separation = 0.0
    rigid_residual = 0.0
    initial_centres = {}
    group_ids = [int(value) for value in np.unique(structural[valid0]) if value >= 0]
    for group in group_ids:
        indices = np.flatnonzero(valid0 & (structural == group))
        if len(indices) < 16:
            continue
        initial_centres[group] = positions[0, indices].mean(0)
        sampled = indices[np.linspace(0, len(indices) - 1, min(len(indices), 256), dtype=int)]
        reference = positions[0, sampled]
        _, neighbours = cKDTree(reference).query(reference, k=min(5, len(sampled)))
        edges = np.unique(np.sort(np.stack((
            np.repeat(np.arange(len(sampled)), neighbours.shape[1] - 1),
            neighbours[:, 1:].reshape(-1),
        ), 1), 1), axis=0)
        rest = np.linalg.norm(reference[edges[:, 0]] - reference[edges[:, 1]], axis=1)
        group_graph_fractions = []
        for frame in range(len(positions)):
            if not active[frame, sampled].all() or not finite[frame, sampled].all():
                group_graph_fractions.append(0.0)
                continue
            current = np.linalg.norm(
                positions[frame, sampled[edges[:, 0]]] - positions[frame, sampled[edges[:, 1]]], axis=1,
            )
            group_graph_fractions.append(
                largest_component_fraction(len(sampled), edges, current <= rest + 0.25 * radius)
            )
        group_graph_min = min(group_graph_fractions, default=1.0)
        run = 0
        for fraction in group_graph_fractions:
            run = run + 1 if fraction < 0.80 else 0
            persistent_graph_cut |= run >= 3
        graph_min = min(graph_min, group_graph_min)
        rigid_indices = indices[np.isin(regions[indices], list(rigid_regions))]
        if len(rigid_indices) >= 16:
            rigid_indices = rigid_indices[np.linspace(0, len(rigid_indices) - 1, min(256, len(rigid_indices)), dtype=int)]
            for frame in range(len(positions)):
                if active[frame, rigid_indices].all() and finite[frame, rigid_indices].all():
                    rigid_residual = max(
                        rigid_residual,
                        kabsch_residual(positions[0, rigid_indices], positions[frame, rigid_indices], radius),
                    )

    substantial = {
        group: np.flatnonzero(valid0 & (structural == group))
        for group in group_ids
        if np.count_nonzero(valid0 & (structural == group)) >= 0.2 * max(valid0.sum(), 1)
    }
    groups = sorted(substantial)
    for left_index, left in enumerate(groups):
        for right in groups[left_index + 1:]:
            initial = np.linalg.norm(initial_centres[left] - initial_centres[right])
            for frame in range(len(positions)):
                li, ri = substantial[left], substantial[right]
                if active[frame, li].any() and active[frame, ri].any():
                    current = np.linalg.norm(
                        positions[frame, li[active[frame, li]]].mean(0)
                        - positions[frame, ri[active[frame, ri]]].mean(0)
                    )
                    group_separation = max(group_separation, float((current - initial) / radius))

    reasons = []
    if nonfinite:
        reasons.append("nonfinite_active_position")
    if out_of_domain:
        reasons.append("out_of_domain_position")
    if float(retention.min()) < 0.95:
        reasons.append("active_point_retention_below_95pct")
    if persistent_graph_cut:
        reasons.append("persistent_graph_large_component_below_80pct")
    if group_separation > 0.25:
        reasons.append("structural_group_separation_over_25pct_radius")
    if rigid_residual > 0.05:
        reasons.append("rigid_group_kabsch_residual_over_5pct_radius")
    return {
        "accepted": not reasons, "reasons": reasons,
        "metrics": {
            "input_valid_points": int(valid0.sum()), "minimum_active_retention": float(retention.min()),
            "nonfinite_active_positions": nonfinite, "out_of_domain_positions": out_of_domain,
            "minimum_graph_largest_component_fraction": float(graph_min),
            "maximum_structural_group_separation_radius": float(group_separation),
            "maximum_rigid_group_kabsch_residual_radius": float(rigid_residual),
        },
    }


def split_rows(rows: list[dict]) -> dict[str, list[dict]]:
    result = {"train": [], "validation": [], "test": []}
    by_cohort = defaultdict(list)
    for row in rows:
        by_cohort[row["cohort"]].append(row)
    usable = min(map(len, by_cohort.values()))
    for cohort, candidates in sorted(by_cohort.items()):
        candidates = sorted(candidates, key=lambda row: stable(row["uid"], cohort))[:usable]
        exact = {"train": 0.8 * len(candidates), "validation": 0.1 * len(candidates), "test": 0.1 * len(candidates)}
        counts = {key: int(value) for key, value in exact.items()}
        remainder = len(candidates) - sum(counts.values())
        tie_order = {"validation": 0, "test": 1, "train": 2}
        for split in sorted(counts, key=lambda key: (-(exact[key] - counts[key]), tie_order[key]))[:remainder]:
            counts[split] += 1
        train_end = counts["train"]
        validation_end = train_end + counts["validation"]
        for split, selected in (
            ("train", candidates[:train_end]),
            ("validation", candidates[train_end:validation_end]),
            ("test", candidates[validation_end:]),
        ):
            result[split].extend(selected)
    for values in result.values():
        values.sort(key=lambda row: row["uid"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--floor-root", type=Path, required=True)
    parser.add_argument("--box-root", type=Path, required=True)
    parser.add_argument("--legacy-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--exclude-uid", action="append", default=[])
    args = parser.parse_args()

    catalogs = {
        "floor": json.loads((args.floor_root / "dataset.json").read_text()),
        "box": json.loads((args.box_root / "dataset.json").read_text()),
    }
    roots = {"floor": args.floor_root, "box": args.box_root}
    indexed = {
        environment: {row["uid"]: row for row in catalog["objects"]}
        for environment, catalog in catalogs.items()
    }
    legacy = json.loads(args.legacy_manifest.read_text())
    prohibited = set().union(*(set(legacy["splits"][split]["uids"]) for split in ("train", "validation", "test")))
    common = sorted(set(indexed["floor"]) & set(indexed["box"]))
    manual_exclusions = set(args.exclude_uid)
    cached = {}
    ledger_path = args.audit_dir / "rollout_ledger.json"
    if ledger_path.is_file():
        prior_ledger = json.loads(ledger_path.read_text())
        if prior_ledger.get("filter_version") == FILTER_VERSION:
            cached = {
                (row["uid"], row["environment"], row["rollout"]): row
                for row in prior_ledger["rows"]
            }
    ledger, eligible, uid_exclusions = [], [], []
    for uid in common:
        source_rows = {environment: indexed[environment][uid] for environment in roots}
        material_types = frozenset(source_rows["floor"]["material_types"])
        static_reasons = []
        if uid in manual_exclusions:
            static_reasons.append("manual_visual_exclusion")
        if uid in prohibited:
            static_reasons.append("legacy_uid")
        if not material_types or not material_types <= SUPPORTED:
            static_reasons.append("unsupported_material_type")
        if any(not row["solver_contract_verified"] for row in source_rows.values()):
            static_reasons.append("solver_contract_unverified")
        if any(row["vlm_repair_count"] for row in source_rows.values()):
            static_reasons.append("vlm_repair_used")
        environments = {}
        for environment, root in roots.items():
            row = source_rows[environment]
            sample_path, metadata_path = root / row["sample"], root / row["metadata"]
            if not sample_path.is_file() or not metadata_path.is_file():
                static_reasons.append(f"missing_{environment}_payload")
                continue
            metadata = json.loads(metadata_path.read_text())
            if metadata["dino"]["valid_point_count"] < MIN_DINO:
                static_reasons.append(f"{environment}_dino_below_25pct")
            material_regions = metadata["simulation"].get("material_regions")
            if material_regions is None:
                material_regions = [
                    {"region_id": material["material_id"], "material_type": material["material_type"]}
                    for material in metadata.get("physics_materials", [])
                ]
            rigid_regions = {
                int(region["region_id"])
                for region in material_regions
                if region["material_type"] == "rigid"
            }
            cached_rows = [cached.get((uid, environment, rollout)) for rollout in range(8)]
            retained = []
            if all(row is not None for row in cached_rows):
                for audit in cached_rows:
                    ledger.append(audit)
                    if audit["accepted"]:
                        retained.append(audit["rollout"])
            else:
                with np.load(sample_path, allow_pickle=False) as data:
                    positions = data["trajectory_positions_m"]
                    active = data["point_active"]
                    structural = data["point_structural_group_ids"]
                    regions = data["point_region_ids"]
                    for rollout in range(len(positions)):
                        audit = audit_rollout(
                            positions[rollout], active[rollout], structural, regions,
                            rigid_regions, environment,
                        )
                        audit = {"uid": uid, "environment": environment, "rollout": rollout, **audit}
                        ledger.append(audit)
                        if audit["accepted"]:
                            retained.append(rollout)
            environments[environment] = {
                "source_root": root.name, "sample": row["sample"], "metadata": row["metadata"],
                "retained_rollouts": retained, "boundary_planes": planes(
                    environment, float(metadata["coordinate_system"]["floor_z_m"]),
                ),
                "sample_sha256": file_hash(sample_path), "metadata_sha256": file_hash(metadata_path),
            }
            if len(retained) < MIN_CLEAN:
                static_reasons.append(f"{environment}_clean_rollouts_below_{MIN_CLEAN}")
        if static_reasons:
            uid_exclusions.append({"uid": uid, "reasons": sorted(set(static_reasons))})
            continue
        cohort = "soft_inclusive" if "soft_solid" in material_types else "rigid_only"
        eligible.append({
            "uid": uid, "cohort": cohort,
            "material_types_for_sampling_and_audit_only": sorted(material_types),
            "material_categories_for_sampling_and_audit_only": source_rows["floor"]["material_categories"],
            "environments": environments,
        })

    splits = split_rows(eligible)
    manifest = {
        "schema_version": 2, "name": NAME, "selection_seed": SEED,
        "purpose": "paired floor/box rigid path with rollout-level breakup quarantine",
        "source_roots": {"floor": args.floor_root.name, "box": args.box_root.name},
        "selection_policy": {
            "paired_uids_only": True, "minimum_clean_rollouts_per_environment": MIN_CLEAN,
            "global_family_sampling": "1:1 rigid:soft-inclusive",
            "corrector_population": "rigid_only", "environment_sampling": "1:1 floor:box",
            "material_metadata_is_sampling_and_audit_only": True,
            "test_split_is_sealed": True, "breakup_filter_version": FILTER_VERSION,
        },
        "views": {
            "rigid_global": {split: [row["uid"] for row in values] for split, values in splits.items()},
            "rigid_corrector": {
                split: [row["uid"] for row in values if row["cohort"] == "rigid_only"]
                for split, values in splits.items()
            },
        },
        "splits": splits,
        "counts": {
            "paired_candidates": len(common), "eligible_before_balancing": len(eligible),
            "selected_uids": {split: len(values) for split, values in splits.items()},
            "selected_by_cohort": {
                split: dict(Counter(row["cohort"] for row in values))
                for split, values in splits.items()
            },
        },
        "audit_artifacts": {
            "rollout_ledger": str(args.audit_dir / "rollout_ledger.json"),
            "uid_exclusions": str(args.audit_dir / "uid_exclusions.json"),
            "review_report": str(args.audit_dir / "review_report.json"),
            "material_distribution": str(args.audit_dir / "material_distribution.json"),
        },
    }
    manifest["manifest_content_sha256"] = canonical_hash(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    (args.audit_dir / "rollout_ledger.json").write_text(json.dumps({"filter_version": FILTER_VERSION, "rows": ledger}, indent=2) + "\n")
    (args.audit_dir / "uid_exclusions.json").write_text(json.dumps(uid_exclusions, indent=2) + "\n")
    flagged = [row for row in ledger if not row["accepted"]]
    controls = sorted((row for row in ledger if row["accepted"]), key=lambda row: stable(f"{row['uid']}:{row['environment']}:{row['rollout']}", "review"))[:max(20, len(flagged) // 10)]
    (args.audit_dir / "review_report.json").write_text(json.dumps({"flagged": flagged, "accepted_controls": controls}, indent=2) + "\n")
    material = {
        split: dict(Counter(category for row in values for category in row["material_categories_for_sampling_and_audit_only"]))
        for split, values in splits.items()
    }
    (args.audit_dir / "material_distribution.json").write_text(json.dumps(material, indent=2) + "\n")
    (args.audit_dir / "eligible_catalog.json").write_text(json.dumps({
        "name": NAME, "filter_version": FILTER_VERSION,
        "source_roots": {"floor": args.floor_root.name, "box": args.box_root.name},
        "rows": eligible,
    }, indent=2) + "\n")
    summary = {
        "manifest": str(args.output), "manifest_content_sha256": manifest["manifest_content_sha256"],
        "manifest_file_sha256": file_hash(args.output), "counts": manifest["counts"],
        "flagged_rollouts": len(flagged), "excluded_uids": len(uid_exclusions),
        "test_payloads_loaded_after_split_assignment": False,
    }
    (args.audit_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
