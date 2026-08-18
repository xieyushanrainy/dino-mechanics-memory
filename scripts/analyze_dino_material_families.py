#!/usr/bin/env python3
"""Train-only DINO material/family audit with held-out validation evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pca-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    pca_rows = {row["uid"]: row for row in json.loads(args.pca_audit.read_text())["objects"]}
    rows, descriptors = [], []
    for split in ("train", "validation"):
        for record in manifest["splits"][split]:
            with np.load(args.dataset / record["sample"], allow_pickle=False) as arrays:
                values = arrays["dino_features"].astype(np.float32)
                values = values[arrays["dino_valid"].astype(bool)]
            descriptor = values.mean(0)
            descriptor /= max(np.linalg.norm(descriptor), 1e-12)
            descriptors.append(descriptor)
            rows.append({
                "uid": record["uid"], "split": split,
                "cohort": record["cohort"],
                "materials": record["material_categories_for_sampling_and_audit_only"],
                "pc1": pca_rows[record["uid"]]["pc1"],
                "pc2": pca_rows[record["uid"]]["pc2"],
            })
    x = np.stack(descriptors)
    train = np.asarray([row["split"] == "train" for row in rows])
    validation = ~train
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x)

    labels = sorted({label for row in rows if row["split"] == "train" for label in row["materials"]})
    mlb = MultiLabelBinarizer(classes=labels)
    y = mlb.fit_transform([row["materials"] for row in rows])
    material_probe = OneVsRestClassifier(LogisticRegression(C=0.25, max_iter=2000, class_weight="balanced"))
    material_probe.fit(z[train], y[train])
    probe_score = material_probe.predict_proba(z[validation])
    evaluated = np.asarray([y[validation, i].sum() > 0 for i in range(len(labels))])

    cohort_y = np.asarray([row["cohort"] == "soft_inclusive" for row in rows], dtype=int)
    cohort_probe = LogisticRegression(C=0.25, max_iter=2000, class_weight="balanced").fit(z[train], cohort_y[train])
    cohort_score = cohort_probe.predict_proba(z[validation])[:, 1]

    similarity = x @ x.T
    train_indices = np.flatnonzero(train)
    validation_indices = np.flatnonzero(validation)
    neighbour_score = np.zeros((len(validation_indices), len(labels)), dtype=np.float32)
    neighbour_rows, jaccards, hit = [], [], []
    for output_index, target_index in enumerate(validation_indices):
        nearest = sorted(train_indices, key=lambda i: -similarity[target_index, i])[:3]
        weights = np.asarray([max(similarity[target_index, i], 0) for i in nearest])
        weights /= max(weights.sum(), 1e-12)
        neighbour_score[output_index] = sum(weights[j] * y[i] for j, i in enumerate(nearest))
        target_set = set(rows[target_index]["materials"])
        neighbour_sets = [set(rows[i]["materials"]) for i in nearest]
        overlaps = [len(target_set & source) / len(target_set | source) for source in neighbour_sets]
        jaccards.append(float(np.mean(overlaps)))
        hit.append(any(target_set & source for source in neighbour_sets))
        neighbour_rows.append({
            "uid": rows[target_index]["uid"], "materials": sorted(target_set),
            "cohort": rows[target_index]["cohort"],
            "neighbours": [{
                "uid": rows[i]["uid"], "materials": rows[i]["materials"],
                "cohort": rows[i]["cohort"], "cosine": float(similarity[target_index, i]),
            } for i in nearest],
        })

    rng = np.random.default_rng(2026)
    random_jaccards = []
    for target_index in validation_indices:
        target_set = set(rows[target_index]["materials"])
        for i in rng.choice(train_indices, 3, replace=False):
            source = set(rows[i]["materials"])
            random_jaccards.append(len(target_set & source) / len(target_set | source))

    per_material = []
    for i, label in enumerate(labels):
        positives = int(y[validation, i].sum())
        per_material.append({
            "material": label,
            "train_count": int(y[train, i].sum()), "validation_count": positives,
            "probe_average_precision": float(average_precision_score(y[validation, i], probe_score[:, i])) if positives else None,
            "top3_average_precision": float(average_precision_score(y[validation, i], neighbour_score[:, i])) if positives else None,
        })
    summary = {
        "contract": {"fit_split": "train", "evaluation_split": "validation", "test_used": False, "labels_audit_only": True},
        "counts": {"train_objects": int(train.sum()), "validation_objects": int(validation.sum()), "materials": len(labels), "multimaterial_train": sum(len(row["materials"]) > 1 for row in rows if row["split"] == "train")},
        "material_probe_micro_average_precision": float(average_precision_score(y[validation][:, evaluated], probe_score[:, evaluated], average="micro")),
        "material_probe_macro_average_precision": float(average_precision_score(y[validation][:, evaluated], probe_score[:, evaluated], average="macro")),
        "top3_dino_micro_average_precision": float(average_precision_score(y[validation][:, evaluated], neighbour_score[:, evaluated], average="micro")),
        "top3_mean_material_jaccard": float(np.mean(jaccards)),
        "random_mean_material_jaccard": float(np.mean(random_jaccards)),
        "top3_any_material_hit_rate": float(np.mean(hit)),
        "cohort_probe_roc_auc": float(roc_auc_score(cohort_y[validation], cohort_score)),
        "cohort_probe_balanced_accuracy": float(balanced_accuracy_score(cohort_y[validation], cohort_score >= 0.5)),
    }
    payload = {"summary": summary, "materials": per_material, "objects": rows, "validation_neighbours": neighbour_rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
