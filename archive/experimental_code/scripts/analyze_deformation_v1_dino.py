#!/usr/bin/env python3
"""Analyze DINO retrieval against deformation amplitude for clean train UIDs.

The analysis derives a 61 pure-soft / 61 pure-rigid training cohort from the
frozen rigid-multiboundary v2 split. It opens floor payloads for training UIDs
only; validation and sealed-test payloads are never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.decomposition import PCA


SELECTION_SEED = "dmm-deformation-pure-cohorts-v1"


def stable(uid: str, namespace: str) -> str:
    return hashlib.sha256(
        f"{SELECTION_SEED}:{namespace}:{uid}".encode()
    ).hexdigest()


def representative_order(rows: list[dict], namespace: str) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        categories = row["material_categories_for_sampling_and_audit_only"]
        primary = sorted(categories)[0] if categories else "unknown"
        groups[primary].append(row)
    for category, values in groups.items():
        values.sort(key=lambda row: stable(row["uid"], f"{namespace}:{category}"))
    result = []
    while groups:
        for category in sorted(list(groups)):
            result.append(groups[category].pop(0))
            if not groups[category]:
                del groups[category]
    return result


def select_rows(manifest: dict) -> list[dict]:
    if manifest.get("name") == "dmm_deformation_pure_cohorts_v1_candidate":
        rows = manifest["splits"]["train"]
        counts = Counter(row["cohort"] for row in rows)
        if counts != {"pure_soft": 61, "pure_rigid": 61}:
            raise ValueError(f"unexpected candidate cohort counts: {counts}")
        return rows
    train = manifest["splits"]["train"]
    soft = [
        row for row in train
        if row["cohort"] == "soft_inclusive"
        and row["environments"]["floor"]["source_root"]
        == "v4_resimulation_runs_150_floor_only_packaged"
        and row["material_types_for_sampling_and_audit_only"] == ["soft_solid"]
    ]
    if len(soft) != 61:
        raise ValueError(f"expected 61 packaged pure-soft train UIDs, found {len(soft)}")
    rigid = representative_order(
        [row for row in train if row["cohort"] == "rigid_only"], "train:rigid",
    )[:len(soft)]
    if len(rigid) != len(soft):
        raise ValueError("insufficient pure-rigid controls")
    return sorted(soft + rigid, key=lambda row: row["uid"])


def canonical_amplitude(
    positions: np.ndarray, active: np.ndarray, rollout_ids: list[int],
) -> dict:
    rollout_maxima = []
    rollout_medians = []
    for rollout in rollout_ids:
        trajectory = positions[rollout].astype(np.float64)
        masks = active[rollout].astype(bool)
        input_mask = masks[0] & masks[1]
        reference = trajectory[1]
        reference_com = reference[input_mask].mean(0)
        reference_shape = reference - reference_com
        radius = np.linalg.norm(reference_shape[input_mask], axis=1).max()
        target = trajectory[2:]
        target_mask = masks[2:] & input_mask[None]
        counts = target_mask.sum(1).clip(min=1)
        com = (target * target_mask[..., None]).sum(1) / counts[:, None]
        centred = target - com[:, None]
        source = reference_shape[None] * target_mask[..., None]
        destination = centred * target_mask[..., None]
        covariance = np.einsum("tni,tnj->tij", source, destination)
        u, singular, vh = np.linalg.svd(covariance)
        rotation = u @ vh
        reflected = np.linalg.det(rotation) < 0
        if reflected.any():
            u[reflected, :, -1] *= -1
            rotation[reflected] = u[reflected] @ vh[reflected]
        canonical = np.einsum("tij,tnj->tni", rotation, centred)
        displacement = canonical - reference_shape[None]
        squared = np.square(displacement).sum(-1)
        rms = np.sqrt((squared * target_mask).sum(1) / counts) / max(radius, 1e-12)
        valid_rotation = (
            (target_mask.sum(1) >= 3)
            & (singular[:, 1] / np.maximum(singular[:, 0], 1e-12) >= 1e-3)
        )
        valid_rms = rms[valid_rotation]
        rollout_maxima.append(float(valid_rms.max()) if len(valid_rms) else 0.0)
        rollout_medians.append(float(np.median(valid_rms)) if len(valid_rms) else 0.0)
    return {
        "retained_rollouts": rollout_ids,
        "rollout_maxima": rollout_maxima,
        "maximum": float(max(rollout_maxima)),
        "median_rollout_maximum": float(np.median(rollout_maxima)),
        "median_frame_amplitude": float(np.median(rollout_medians)),
    }


def correlation(x: np.ndarray, y: np.ndarray) -> dict:
    result = spearmanr(x, y)
    return {"spearman_rho": float(result.statistic), "p_value": float(result.pvalue)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points-per-object", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    rows = select_rows(manifest)
    rng = np.random.default_rng(args.seed)
    objects, descriptors, pca_points = [], [], []
    for index, row in enumerate(rows, 1):
        environment = row["environments"]["floor"]
        path = args.dataset / environment["source_root"] / environment["sample"]
        with np.load(path, allow_pickle=False) as arrays:
            dino = arrays["dino_features"].astype(np.float32)
            dino = dino[arrays["dino_valid"].astype(bool)]
            amplitude = canonical_amplitude(
                arrays["trajectory_positions_m"], arrays["point_active"],
                environment["retained_rollouts"],
            )
        descriptor = dino.mean(0)
        descriptor /= max(float(np.linalg.norm(descriptor)), 1e-12)
        descriptors.append(descriptor)
        count = min(args.points_per_object, len(dino))
        pca_points.append(dino[rng.choice(len(dino), count, replace=False)])
        objects.append({
            "uid": row["uid"],
            "cohort": (
                "pure_soft" if row["cohort"] in {"soft_inclusive", "pure_soft"}
                else "pure_rigid"
            ),
            "materials_audit_only": row["material_categories_for_sampling_and_audit_only"],
            "source_root": environment["source_root"],
            "dino_valid_points": len(dino),
            "deformation": amplitude,
        })
        print(f"[{index:03d}/{len(rows)}] {row['uid']}", flush=True)

    descriptor_matrix = np.stack(descriptors)
    similarity = descriptor_matrix @ descriptor_matrix.T
    point_matrix = np.concatenate(pca_points)
    pca = PCA(n_components=2, svd_solver="randomized", random_state=args.seed)
    pca.fit(point_matrix)
    object_xy = pca.transform(descriptor_matrix)
    for row, xy in zip(objects, object_xy):
        row["dino_pc1"], row["dino_pc2"] = map(float, xy)

    maximum = np.asarray([row["deformation"]["maximum"] for row in objects])
    median_maximum = np.asarray([
        row["deformation"]["median_rollout_maximum"] for row in objects
    ])
    cohorts = np.asarray([row["cohort"] for row in objects])
    soft = cohorts == "pure_soft"
    rigid = cohorts == "pure_rigid"
    log_maximum = np.log10(maximum + 1e-5)

    pair_distance, pair_gap, pair_same = [], [], []
    for left in range(len(objects)):
        for right in range(left + 1, len(objects)):
            pair_distance.append(1 - float(similarity[left, right]))
            pair_gap.append(abs(maximum[left] - maximum[right]))
            pair_same.append(cohorts[left] == cohorts[right])
    pair_distance = np.asarray(pair_distance)
    pair_gap = np.asarray(pair_gap)
    pair_same = np.asarray(pair_same)

    retrieval = []
    for query in range(len(objects)):
        candidates = [index for index in range(len(objects)) if index != query]
        nearest = sorted(candidates, key=lambda index: -similarity[query, index])[:3]
        predicted = float(maximum[nearest].mean())
        retrieval.append({
            "uid": objects[query]["uid"],
            "query_cohort": cohorts[query],
            "query_deformation_maximum": float(maximum[query]),
            "top3_mean_deformation": predicted,
            "absolute_error": abs(predicted - float(maximum[query])),
            "soft_neighbour_count": int(sum(soft[index] for index in nearest)),
            "neighbours": [
                {
                    "uid": objects[index]["uid"],
                    "cohort": cohorts[index],
                    "cosine_similarity": float(similarity[query, index]),
                    "deformation_maximum": float(maximum[index]),
                }
                for index in nearest
            ],
        })

    retrieval_soft = [row for row in retrieval if row["query_cohort"] == "pure_soft"]
    retrieval_rigid = [row for row in retrieval if row["query_cohort"] == "pure_rigid"]
    test = mannwhitneyu(maximum[soft], maximum[rigid], alternative="two-sided")
    summary = {
        "contract": {
            "selection_seed": SELECTION_SEED,
            "source_manifest": str(args.manifest),
            "source_manifest_content_sha256": manifest["manifest_content_sha256"],
            "split": "train_only",
            "test_payloads_opened": False,
            "validation_payloads_opened": False,
            "environment": "floor_only",
            "cohorts": "61 packaged pure-soft + 61 pure-rigid controls",
            "deformation_amplitude": (
                "maximum over retained clean rollouts and future frames of "
                "object-level Kabsch-canonical RMS displacement / radius"
            ),
            "retrieval_descriptor": "L2-normalized mean valid point DINO",
        },
        "counts": {
            "objects": len(objects),
            "pure_soft": int(soft.sum()),
            "pure_rigid": int(rigid.sum()),
            "pca_fit_points": len(point_matrix),
            "retained_floor_rollouts": int(sum(
                len(row["deformation"]["retained_rollouts"]) for row in objects
            )),
        },
        "deformation_distribution": {
            cohort: {
                "minimum": float(values.min()),
                "median": float(np.median(values)),
                "mean": float(values.mean()),
                "p90": float(np.quantile(values, 0.9)),
                "maximum": float(values.max()),
                "below_1pct": int((values < 0.01).sum()),
                "1_to_5pct": int(((values >= 0.01) & (values < 0.05)).sum()),
                "5_to_20pct": int(((values >= 0.05) & (values < 0.20)).sum()),
                "at_least_20pct": int((values >= 0.20).sum()),
            }
            for cohort, values in (
                ("all", maximum), ("pure_soft", maximum[soft]),
                ("pure_rigid", maximum[rigid]),
            )
        },
        "dino_vs_deformation": {
            "pc1_vs_log_maximum_all": correlation(object_xy[:, 0], log_maximum),
            "pc2_vs_log_maximum_all": correlation(object_xy[:, 1], log_maximum),
            "pc1_vs_log_maximum_soft": correlation(object_xy[soft, 0], log_maximum[soft]),
            "pc2_vs_log_maximum_soft": correlation(object_xy[soft, 1], log_maximum[soft]),
            "pairwise_distance_vs_amplitude_gap_all": correlation(pair_distance, pair_gap),
            "pairwise_distance_vs_amplitude_gap_same_cohort": correlation(
                pair_distance[pair_same], pair_gap[pair_same],
            ),
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        },
        "cohort_amplitude_test": {
            "test": "two-sided Mann-Whitney U, exploratory",
            "statistic": float(test.statistic),
            "p_value": float(test.pvalue),
        },
        "leave_one_uid_out_top3": {
            "overall_amplitude_mae": float(np.mean([row["absolute_error"] for row in retrieval])),
            "pure_soft_amplitude_mae": float(np.mean([row["absolute_error"] for row in retrieval_soft])),
            "pure_rigid_amplitude_mae": float(np.mean([row["absolute_error"] for row in retrieval_rigid])),
            "soft_queries_all_rigid_rate": float(np.mean([
                row["soft_neighbour_count"] == 0 for row in retrieval_soft
            ])),
            "soft_queries_majority_rigid_rate": float(np.mean([
                row["soft_neighbour_count"] <= 1 for row in retrieval_soft
            ])),
            "rigid_queries_all_soft_rate": float(np.mean([
                row["soft_neighbour_count"] == 3 for row in retrieval_rigid
            ])),
            "rigid_queries_majority_soft_rate": float(np.mean([
                row["soft_neighbour_count"] >= 2 for row in retrieval_rigid
            ])),
            "mean_soft_neighbours_for_soft_query": float(np.mean([
                row["soft_neighbour_count"] for row in retrieval_soft
            ])),
            "mean_soft_neighbours_for_rigid_query": float(np.mean([
                row["soft_neighbour_count"] for row in retrieval_rigid
            ])),
        },
        "median_rollout_maximum_correlation": correlation(maximum, median_maximum),
        "visualization_review": {
            "largest_pure_soft_amplitudes": [
                objects[index]["uid"]
                for index in np.where(soft)[0][np.argsort(maximum[soft])[-6:][::-1]]
            ],
            "rigid_apparent_deformation_outliers": [
                objects[index]["uid"]
                for index in np.where(rigid & (maximum >= 0.01))[0][
                    np.argsort(maximum[rigid & (maximum >= 0.01)])[::-1]
                ]
            ],
            "soft_queries_with_all_rigid_top3": [
                row["uid"] for row in retrieval_soft
                if row["soft_neighbour_count"] == 0
            ],
            "rigid_queries_with_all_soft_top3": [
                row["uid"] for row in retrieval_rigid
                if row["soft_neighbour_count"] == 3
            ],
        },
    }
    payload = {"summary": summary, "objects": objects, "retrieval": retrieval}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
