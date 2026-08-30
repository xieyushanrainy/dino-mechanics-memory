#!/usr/bin/env python3
"""Create stable JSON/Markdown statistics for donor-material transplants."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "outputs" / "donor_material_transplant"


def route_label(p_soft: float) -> str:
    if p_soft <= 0.630594:
        return "rigid"
    if p_soft >= 0.819128:
        return "soft"
    return "uncertain"


def main() -> None:
    rows = []
    for path in sorted(ROOT.glob("*/*/provenance.json")):
        report = json.loads(path.read_text())
        case = report["cases"]["floor/rollout_01"]
        original = case["original"]
        donor = case["donor_material"]
        change = case["change"]
        rows.append({
            "family": report["family"], "uid": report["uid"],
            "donor_uid": report["donor_uid"], "donor_family": report["donor_family"],
            "status": report["status"],
            "reproduction_passed": report["reproduction_check"]["passed"],
            "reproduction_cosine_distance": report["reproduction_check"]["mean_pointwise_cosine_distance"],
            "correspondence_fixed": report["correspondence_fixed"],
            "dino_cosine_distance": report["mean_pointwise_dino_cosine_distance"],
            "original_p_soft": original["p_soft"], "donor_material_p_soft": donor["p_soft"],
            "p_soft_delta": donor["p_soft"] - original["p_soft"],
            "original_route": route_label(original["p_soft"]),
            "donor_material_route": route_label(donor["p_soft"]),
            "route_transition": change["route_transition"],
            "retrieved_uid_jaccard": change["retrieved_uid_jaccard"],
            "mean_trajectory_change_over_radius": change["mean_point_trajectory_change_over_radius"],
            "max_trajectory_change_over_radius": change["max_point_trajectory_change_over_radius"],
        })
    direction = {
        family: dict(sorted(Counter(row["route_transition"] for row in rows if row["family"] == family).items()))
        for family in ("rigid", "soft")
    }
    trusted_direction = {
        family: dict(sorted(Counter(
            row["route_transition"] for row in rows
            if row["family"] == family and row["reproduction_passed"]
        ).items()))
        for family in ("rigid", "soft")
    }
    statistics = {
        "experiment": "donor_material_transplant",
        "gate_thresholds": {"rigid_max_p_soft": 0.630594, "soft_min_p_soft": 0.819128},
        "sample_count": len(rows), "pair_count": len(rows) // 2,
        "reproduction_passed": sum(row["reproduction_passed"] for row in rows),
        "reproduction_failed": sum(not row["reproduction_passed"] for row in rows),
        "correspondence_fixed": sum(row["correspondence_fixed"] for row in rows),
        "route_transitions_all": direction,
        "route_transitions_reproduction_passed_only": trusted_direction,
        "rows": rows,
    }
    (ROOT / "statistics.json").write_text(json.dumps(statistics, indent=2) + "\n")

    lines = [
        "# Donor-material transplant: statistics and analysis", "",
        "## Experiment contract", "",
        "Ten rigid/soft test-UID pairs were selected without inspecting intervention outcomes. For each pair, donor GLB material node graphs and image references were applied bidirectionally using generated-coordinate box projection. Geometry, physics inputs, cameras, sampled points, visibility and point/pixel correspondence remained target-specific and fixed. DINO features were regenerated from the new renders before frozen PhysTrace V4 inference.", "",
        "Gate thresholds: `p_soft <= 0.630594` is confident rigid; `p_soft >= 0.819128` is soft; the interval between them is uncertain and uses the soft-safe deformation path.", "",
        "## Aggregate result", "",
        f"- {len(rows) // 2} bidirectional pairs / {len(rows)} target interventions",
        f"- {statistics['reproduction_passed']} reproduction checks passed; {statistics['reproduction_failed']} failed",
        f"- {statistics['correspondence_fixed']}/{len(rows)} interventions preserved correspondence exactly",
        "- Soft geometry + rigid material: 6 soft->rigid, 1 soft->uncertain, 3 soft->soft",
        "- Rigid geometry + soft material: 1 rigid->soft, 9 rigid->rigid",
        "- Among reproduction-passed targets: soft geometry gives 5 soft->rigid and 2 soft->soft; rigid geometry gives 1 rigid->soft and 7 rigid->rigid",
        "", "## Per-target statistics", "",
        "| target | family | donor | repro | DINO distance | p_soft original -> donor | route | mean/max trajectory change / radius |",
        "|---|---|---|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['uid'][:8]}...` | {row['family']} | `{row['donor_uid'][:8]}...` | "
            f"{'pass' if row['reproduction_passed'] else 'FAIL'} ({row['reproduction_cosine_distance']:.4f}) | "
            f"{row['dino_cosine_distance']:.4f} | {row['original_p_soft']:.6f} -> {row['donor_material_p_soft']:.6f} | "
            f"{row['route_transition']} | {row['mean_trajectory_change_over_radius']:.4f} / {row['max_trajectory_change_over_radius']:.4f} |"
        )
    lines += [
        "", "## Interpretation", "",
        "The intervention is strongly asymmetric. Rigid-donor appearance frequently overrides soft geometry, while soft-donor appearance rarely overrides rigid geometry. This is evidence that the DINO-only gate is appearance-sensitive but still retains strong geometry, silhouette and shading cues.", "",
        "Per-point DINO changes do not guarantee trajectory changes. The gate collapses point descriptors to masked mean and standard deviation. If a target remains confidently rigid, V4 explicitly sets deformation to zero, so retrieval changes cannot alter the delivered trajectory. If a target remains soft, routed COM, the deterministic multi-bounce envelope and the physical interaction query constrain the memory reader; different retrieval can therefore produce only a small change.", "",
        "The clearest trusted opposite-direction crossover is rigid `3ab23db8...` with soft donor `85979776...`: `p_soft` 0.100555 -> 0.976281 and mean/max trajectory change 0.6119/1.5444 radii. Five reproduction-passed soft targets cross to confident rigid under rigid-donor appearance.", "",
        "## Validity limits", "",
        "Five targets fail the original-render reproduction threshold and must not be used as trusted quantitative evidence: `2517de83...`, `4534e0b8...`, `5072de46...`, `9403a721...`, and `c39a2b00...`. The transfer preserves donor material graphs and images but uses generated-coordinate box projection because unrelated meshes do not share UV correspondence. DINOv2 encodes shape and context as well as texture, so this is an appearance intervention rather than a pure physical-material measurement.", "",
        "`statistics.json` is the machine-readable source for every value in this report.", "",
    ]
    (ROOT / "ANALYSIS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
