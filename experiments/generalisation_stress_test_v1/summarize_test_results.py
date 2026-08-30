#!/usr/bin/env python3
"""Aggregate results from all four experiments into compact result tables, a
rendering index, and a failure sheet. Torch-free: only reads JSON provenance
and ledger files already written by the run_test_*.py scripts, so this can
run in any Python + numpy environment, including this connected-folder shell.

Aggregation policy (see plan "Quantitative reporting"): aggregate first by
rollout within UID, then across UIDs, so objects with more successful
rendered conditions do not dominate. Soft/rigid families and floor/box
environments are kept separate before any combined mean. No claim of
statistical population generalisation is made from three UIDs per family.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

EXPERIMENTS = ("baseline", "boundary_intervention", "autoregressive_rollout", "appearance_intervention")


def load_ledger(experiment: str) -> list:
    path = common.OUTPUT_ROOT / experiment / "ledger.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def uid_mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def family_stats(per_uid_means: list) -> dict:
    values = [v for v in per_uid_means if v is not None]
    if not values:
        return {"n_uids": 0, "median": None, "min": None, "max": None}
    return {
        "n_uids": len(values), "median": statistics.median(values),
        "min": min(values), "max": max(values),
    }


def summarize_baseline(selection: dict) -> dict:
    ledger = load_ledger("baseline")
    status_counts = Counter(r["status"] for r in ledger)
    rows = []
    per_uid_env = defaultdict(list)  # (family, uid, environment) -> [final_frame_error]
    for record in selection["selected"]:
        uid, family = record["uid"], record["family"]
        for environment in ("floor", "box"):
            for rollout in record["selected_rollouts"]:
                case_dir = common.case_dir("baseline", family, uid, environment, rollout, "original")
                provenance = load_json(case_dir / "provenance.json")
                failure = load_json(case_dir / "failure.json")
                row = {
                    "uid": uid, "family": family, "environment": environment, "rollout": rollout,
                    "status": "success" if provenance else ("failed" if failure else "not_run"),
                    "final_frame_error": provenance.get("final_frame_radius_normalised_point_error") if provenance else None,
                    "route": provenance.get("route_name") if provenance else None,
                    "p_soft": provenance.get("p_soft") if provenance else None,
                }
                rows.append(row)
                if row["final_frame_error"] is not None:
                    per_uid_env[(family, uid, environment)].append(row["final_frame_error"])

    per_uid = defaultdict(list)
    for (family, uid, environment), values in per_uid_env.items():
        per_uid[(family, uid)].append((environment, uid_mean(values)))

    family_env_summary = {}
    for family in ("soft", "rigid"):
        family_env_summary[family] = {}
        for environment in ("floor", "box"):
            means = [
                uid_mean(per_uid_env.get((family, record["uid"], environment), []))
                for record in selection["selected"] if record["family"] == family
            ]
            family_env_summary[family][environment] = family_stats(means)
        combined_means = [
            uid_mean([m for env, m in per_uid.get((family, record["uid"]), []) if m is not None])
            for record in selection["selected"] if record["family"] == family
        ]
        family_env_summary[family]["combined"] = family_stats(combined_means)

    return {
        "total_cases": len(rows), "expected_cases": 48,
        "status_counts": dict(status_counts),
        "rows": rows, "family_environment_summary": family_env_summary,
        "note": "final_frame_error := radius-normalised point error at frame 60 vs ground truth. "
                "n=3 UIDs per family: medians/ranges only, no population generalisation claim.",
    }


def summarize_boundary(selection: dict) -> dict:
    ledger = load_ledger("boundary_intervention")
    status_counts = Counter(r["status"] for r in ledger)
    condition_status = Counter()
    per_case = []
    for record in selection["selected"]:
        uid, family = record["uid"], record["family"]
        for environment in ("floor", "box"):
            for rollout in record["selected_rollouts"]:
                case_dir = common.case_dir("boundary_intervention", family, uid, environment, rollout, "")
                provenance = load_json(case_dir / "provenance.json")
                if not provenance:
                    continue
                for condition in provenance.get("conditions", []):
                    condition_status[condition["status"]] += 1
                    per_case.append({
                        "uid": uid, "family": family, "environment": environment, "rollout": rollout,
                        "condition": condition["condition"], "status": condition["status"],
                        "minimum_signed_distance_pre_projection": condition.get("minimum_signed_distance_pre_projection"),
                        "post_projection_penetration": condition.get("post_projection_penetration"),
                        "route_changed_vs_original": condition.get("route_changed_vs_original"),
                    })
    route_change_flags = [row for row in per_case if row.get("route_changed_vs_original")]
    return {
        "case_status_counts": dict(status_counts),
        "condition_status_counts": dict(condition_status),
        "route_changes_flagged_as_implementation_error": len(route_change_flags),
        "route_change_rows": route_change_flags,
        "per_case_conditions": per_case,
    }


def summarize_autoregressive(selection: dict) -> dict:
    ledger = load_ledger("autoregressive_rollout")
    status_counts = Counter(r["status"] for r in ledger)
    per_method_final_error = defaultdict(list)
    route_change_cases = []
    for record in selection["selected"]:
        uid, family = record["uid"], record["family"]
        for environment in ("floor", "box"):
            for rollout in record["selected_rollouts"]:
                case_dir = common.case_dir("autoregressive_rollout", family, uid, environment, rollout, "")
                provenance = load_json(case_dir / "provenance.json")
                if not provenance:
                    continue
                for method, metrics in provenance.get("metrics_by_method", {}).items():
                    if "final_frame_point_error" in metrics:
                        per_method_final_error[method].append(metrics["final_frame_point_error"])
                    if metrics.get("route_changed_across_chunks"):
                        route_change_cases.append({"uid": uid, "environment": environment, "rollout": rollout, "method": method})
    method_summary = {
        method: {"n_cases": len(values), "median_final_frame_error": statistics.median(values) if values else None,
                  "min": min(values) if values else None, "max": max(values) if values else None}
        for method, values in per_method_final_error.items()
    }
    return {
        "case_status_counts": dict(status_counts),
        "final_frame_error_by_method": method_summary,
        "route_changes_across_chunks_flagged_as_implementation_error": route_change_cases,
    }


def summarize_appearance(selection: dict) -> dict:
    ledger = load_ledger("appearance_intervention")
    status_counts = Counter(r["status"] for r in ledger)
    reproduction = []
    for record in selection["selected"]:
        out_dir = common.OUTPUT_ROOT / "appearance_intervention" / record["family"] / record["uid"]
        provenance = load_json(out_dir / "provenance.json")
        if provenance:
            reproduction.append({
                "uid": record["uid"], "family": record["family"],
                "reproduction_check_passed": provenance.get("reproduction_check_passed"),
                "reproduction_check": provenance.get("reproduction_check"),
                "replaced": provenance.get("replaced"),
            })
    return {"case_status_counts": dict(status_counts), "reproduction_checks": reproduction}


def build_failure_sheet(selection: dict) -> list:
    failures = []
    for experiment in EXPERIMENTS:
        for record in load_ledger(experiment):
            if record["status"] not in ("success",):
                failures.append({"experiment": experiment, **record})
    return failures


def build_index_markdown(selection: dict, summary: dict) -> str:
    lines = ["# Generalisation stress test v1 -- results index", ""]
    lines.append(f"Selection seed: {selection['selection_seed']}")
    lines.append("")
    lines.append("## Selected UIDs")
    lines.append("")
    for record in selection["selected"]:
        lines.append(f"- {record['uid']} ({record['cohort']}, family={record['family']}), "
                      f"rollouts={record['selected_rollouts']}")
    lines.append("")
    for experiment in EXPERIMENTS:
        lines.append(f"## {experiment}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(summary[experiment].get("status_counts_top_level", summary[experiment]), indent=2)[:2000])
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    selection = common.load_selection()
    summary = {
        "baseline": summarize_baseline(selection),
        "boundary_intervention": summarize_boundary(selection),
        "autoregressive_rollout": summarize_autoregressive(selection),
        "appearance_intervention": summarize_appearance(selection),
        "selected_uids": selection["selected_uids"],
        "selection_seed": selection["selection_seed"],
    }
    failures = build_failure_sheet(selection)
    summary["failure_sheet"] = failures

    common.atomic_write_json(common.OUTPUT_ROOT / "summary.json", summary)
    index_markdown = build_index_markdown(selection, summary)
    (common.OUTPUT_ROOT / "INDEX.md").write_text(index_markdown)

    print(json.dumps({
        "baseline_cases": summary["baseline"]["total_cases"],
        "baseline_status_counts": summary["baseline"]["status_counts"],
        "boundary_condition_status_counts": summary["boundary_intervention"]["condition_status_counts"],
        "autoregressive_status_counts": summary["autoregressive_rollout"]["case_status_counts"],
        "appearance_status_counts": summary["appearance_intervention"]["case_status_counts"],
        "total_failures_across_all_experiments": len(failures),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
