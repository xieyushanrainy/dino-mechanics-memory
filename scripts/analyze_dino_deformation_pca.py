#!/usr/bin/env python3
"""Audit pooled/point DINO distribution against measured deformation scale."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--deformation-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points-per-object", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    deformation = json.loads(args.deformation_audit.read_text())
    deformation_by_uid = {
        row["uid"]: row
        for split in ("train", "validation")
        for row in deformation["splits"][split]
    }
    rng = np.random.default_rng(args.seed)
    sampled_train, rows, descriptors = [], [], []
    for split in ("train", "validation"):
        for record in manifest["splits"][split]:
            uid = record["uid"]
            with np.load(args.dataset / record["sample"], allow_pickle=False) as arrays:
                values = arrays["dino_features"].astype(np.float32)
                values = values[arrays["dino_valid"].astype(bool)]
            if split == "train":
                count = min(args.points_per_object, len(values))
                sampled_train.append(values[rng.choice(len(values), count, replace=False)])
            descriptor = values.mean(0)
            descriptor /= max(np.linalg.norm(descriptor), 1e-12)
            descriptors.append(descriptor)
            audit = deformation_by_uid[uid]
            rows.append({
                "uid": uid,
                "split": split,
                "cohort": record["cohort"],
                "materials": record["material_categories_for_sampling_and_audit_only"],
                "soft_fraction": audit["soft_point_fraction"],
                "deformation_max": audit["max_rollout_deformation_rms_radius"],
                "deformation_median": audit["median_rollout_deformation_rms_radius"],
                "active_fraction": audit["max_fraction_points_over_1pct_radius"],
                "dino_valid_points": record["dino_valid_point_count"],
            })

    point_matrix = np.concatenate(sampled_train)
    pca = PCA(n_components=2, svd_solver="randomized", random_state=args.seed)
    pca.fit(point_matrix)
    object_xy = pca.transform(np.stack(descriptors))
    for row, xy in zip(rows, object_xy):
        row["pc1"], row["pc2"] = float(xy[0]), float(xy[1])

    train_indices = [i for i, row in enumerate(rows) if row["split"] == "train"]
    validation_indices = [i for i, row in enumerate(rows) if row["split"] == "validation"]
    descriptor_matrix = np.stack(descriptors)
    similarities = descriptor_matrix @ descriptor_matrix.T
    neighbour_rows = []
    for target_index in validation_indices:
        nearest = sorted(train_indices, key=lambda i: -similarities[target_index, i])[:3]
        target = rows[target_index]
        prediction = float(np.mean([rows[i]["deformation_max"] for i in nearest]))
        neighbour_rows.append({
            "uid": target["uid"],
            "deformation_max": target["deformation_max"],
            "top3_prediction": prediction,
            "absolute_error": abs(prediction - target["deformation_max"]),
            "neighbours": [
                {
                    "uid": rows[i]["uid"],
                    "cosine": float(similarities[target_index, i]),
                    "deformation_max": rows[i]["deformation_max"],
                }
                for i in nearest
            ],
        })

    pair_distance, pair_deformation_gap = [], []
    for offset, i in enumerate(train_indices):
        for j in train_indices[offset + 1:]:
            pair_distance.append(1.0 - float(similarities[i, j]))
            pair_deformation_gap.append(abs(rows[i]["deformation_max"] - rows[j]["deformation_max"]))
    train_scale = np.asarray([rows[i]["deformation_max"] for i in train_indices])
    log_scale = np.log10(train_scale + 1e-5)
    summary = {
        "contract": {
            "pca_fit_split": "train",
            "projected_splits": ["train", "validation"],
            "test_used": False,
            "pca_fit": "deterministic stratified sample of raw valid point-level DINO embeddings",
            "retrieval_descriptor": "L2-normalized mean valid point DINO, matching the memory-bank retrieval key",
            "deformation_scale": "maximum rollout canonical non-rigid RMS divided by object radius",
        },
        "counts": {
            "train_objects": len(train_indices),
            "validation_objects": len(validation_indices),
            "pca_fit_points": len(point_matrix),
        },
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "train_spearman_pc1_vs_log_deformation": float(spearmanr(object_xy[train_indices, 0], log_scale).statistic),
        "train_spearman_pc2_vs_log_deformation": float(spearmanr(object_xy[train_indices, 1], log_scale).statistic),
        "train_pairwise_dino_distance_vs_deformation_gap_spearman": float(
            spearmanr(pair_distance, pair_deformation_gap).statistic
        ),
        "validation_top3_dino_deformation_mae": float(np.mean([row["absolute_error"] for row in neighbour_rows])),
        "train_deformation_distribution": {
            "zero_like_below_1pct": int((train_scale < 0.01).sum()),
            "weak_1_to_5pct": int(((train_scale >= 0.01) & (train_scale < 0.05)).sum()),
            "moderate_5_to_20pct": int(((train_scale >= 0.05) & (train_scale < 0.20)).sum()),
            "strong_at_least_20pct": int((train_scale >= 0.20).sum()),
            "median": float(np.median(train_scale)),
            "maximum": float(train_scale.max()),
        },
    }
    payload = {"summary": summary, "objects": rows, "validation_neighbours": neighbour_rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
