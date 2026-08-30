#!/usr/bin/env python3
"""Visualize Experiment A (appearance intervention): for one UID, shows the
six rendered material conditions side by side, plus how much each
appearance swap actually changed the predicted trajectory versus the
"original" appearance, for one (environment, rollout) case at a time.

Torch-free and re-run-free: everything plotted here was already computed by
run_test_appearance_intervention.py and is read straight from that UID's
provenance.json ("comparison_vs_original", already per-frame and
per-condition) plus the six already-rendered "front.webp" thumbnails under
renders/<condition>/views/. This does not call Blender or re-run inference,
and does not modify anything under runs/ -- it only writes new PNGs into a
`_visualizations` subfolder alongside the existing output.

Usage (from this directory):
    # One UID, its first available (environment, rollout) case
    python3 visualize_appearance_intervention.py --uid <uid>

    # A specific case within that UID
    python3 visualize_appearance_intervention.py --uid <uid> --case floor/rollout_01

    # Every case actually present for that UID
    python3 visualize_appearance_intervention.py --uid <uid> --all-cases

    # Every UID found on disk (one figure per UID's first available case)
    python3 visualize_appearance_intervention.py --all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: never try to open a window
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import appearance_materials  # noqa: E402

EXPERIMENT = "appearance_intervention"
CONDITION_ORDER = appearance_materials.CONDITION_ORDER  # ("original", "neutral_matte_grey", ...)
CHANGED_CONDITIONS = tuple(c for c in CONDITION_ORDER if c != "original")
CONDITION_COLORS = dict(zip(
    CHANGED_CONDITIONS,
    ["tab:gray", "tab:blue", "saddlebrown", "tab:orange", "tab:red"],
))
DEFAULT_VIS_DIR_NAME = "_visualizations"


def discover_uids(root: Path, *, family: str = None, uid: str = None) -> list[dict]:
    """Filesystem-driven scan for any <family>/<uid>/ directory with a
    provenance.json, regardless of run status (success or
    reproduction_check_failed both still write one)."""
    uids = []
    if not root.is_dir():
        return uids
    for family_dir in sorted(root.iterdir()):
        if not family_dir.is_dir() or family_dir.name.startswith("_"):
            continue
        if family is not None and family_dir.name != family:
            continue
        for uid_dir in sorted(family_dir.iterdir()):
            if not uid_dir.is_dir():
                continue
            if uid is not None and uid_dir.name != uid:
                continue
            if not (uid_dir / "provenance.json").is_file():
                continue
            uids.append({"family": family_dir.name, "uid": uid_dir.name, "out_dir": uid_dir})
    return uids


def load_provenance(out_dir: Path) -> dict:
    return json.loads((out_dir / "provenance.json").read_text())


def available_case_keys(provenance: dict) -> list[str]:
    """Union of every 'environment/rollout_NN' key that appears under any
    condition's comparison_vs_original, in a stable order."""
    comparison = provenance.get("comparison_vs_original", {})
    keys = []
    for per_case in comparison.values():
        for key in per_case:
            if key not in keys:
                keys.append(key)
    return sorted(keys)


def load_thumbnail(out_dir: Path, condition: str) -> "np.ndarray | None":
    path = out_dir / "renders" / condition / "views" / "front.webp"
    if not path.is_file():
        return None
    with Image.open(path) as opened:
        return np.asarray(opened.convert("RGB"))


def plot_case(provenance: dict, out_dir: Path, case_key: str, out_path: Path) -> None:
    comparison = provenance.get("comparison_vs_original", {})
    dino_summaries = provenance.get("condition_dino_summaries", {})
    conditions_with_data = [c for c in CHANGED_CONDITIONS if case_key in comparison.get(c, {})]

    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(2, 6, height_ratios=(1.0, 1.6), hspace=0.45, wspace=0.35)

    # --- Top row: one thumbnail per condition (including "original") ---
    for column, condition in enumerate(CONDITION_ORDER):
        ax = fig.add_subplot(grid[0, column])
        thumbnail = load_thumbnail(out_dir, condition)
        status = dino_summaries.get(condition, {}).get("status", "missing")
        if thumbnail is not None:
            ax.imshow(thumbnail)
        else:
            ax.text(0.5, 0.5, "no render", ha="center", va="center", transform=ax.transAxes, fontsize=8)
        border_color = "black" if condition == "original" else CONDITION_COLORS.get(condition, "grey")
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3 if condition in conditions_with_data or condition == "original" else 1)
        ax.set_xticks([])
        ax.set_yticks([])
        label = condition + ("" if status == "success" else f"\n({status})")
        ax.set_title(label, fontsize=8)

    # --- Bottom-left: 3 per-frame change curves vs original ---
    for panel_index, (field, ylabel) in enumerate([
        ("com_trajectory_change_by_frame", "||com - com_original|| / radius"),
        ("point_trajectory_change_by_frame", "mean point disp. / radius"),
        ("so3_trajectory_change_by_frame", "geodesic angle (rad)"),
    ]):
        ax = fig.add_subplot(grid[1, panel_index * 2:panel_index * 2 + 2])
        for condition in conditions_with_data:
            series = comparison[condition][case_key].get(field)
            if series is None:
                continue
            ax.plot(np.arange(len(series)), series, color=CONDITION_COLORS.get(condition), label=condition)
        ax.set_title(field.replace("_", " "), fontsize=9)
        ax.set_xlabel("frame")
        ax.set_ylabel(ylabel, fontsize=8)
        if panel_index == 0:
            ax.legend(fontsize=7, loc="best")

    case_environment, case_rollout = case_key.split("/") if "/" in case_key else (case_key, "?")
    route_lines = []
    for condition in conditions_with_data:
        transition = comparison[condition][case_key].get("route_transition", "?")
        peak_def = comparison[condition][case_key].get("peak_deformation_over_radius")
        jaccard = comparison[condition][case_key].get("retrieved_uid_jaccard_vs_original")
        dino_dist = comparison[condition][case_key].get("mean_pointwise_dino_cosine_distance_vs_original")
        route_lines.append(
            f"{condition}: route {transition}  peak_deform={peak_def:.3f}  "
            f"retrieval_jaccard={jaccard:.2f}  dino_cos_dist={dino_dist:.3f}"
        )
    reproduction = provenance.get("reproduction_check")
    repro_line = ""
    if reproduction is not None:
        repro_line = (
            f"  |  original-condition DINO reproduction check: "
            f"cos_dist={reproduction.get('mean_pointwise_cosine_distance'):.4f} "
            f"passed={reproduction.get('passed')}"
        )
    title = (
        f"{provenance.get('uid', '?')} ({provenance.get('family', '?')})  case={case_key}  "
        f"status={provenance.get('status', '?')}{repro_line}\n" + "\n".join(route_lines)
    )
    fig.suptitle(title, fontsize=8.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.90 if len(route_lines) <= 3 else 0.85))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uid")
    parser.add_argument("--family", choices=("soft", "rigid"))
    parser.add_argument("--case", help="'environment/rollout_NN', e.g. floor/rollout_01. Default: first case available.")
    parser.add_argument("--all-cases", action="store_true", help="Visualize every case available for the selected UID(s)")
    parser.add_argument("--all", action="store_true", help="Visualize every UID found on disk (implies looping UIDs; combine with --all-cases for every case too)")
    parser.add_argument("--output-dir", type=Path, default=None,
                         help=f"Defaults to runs/.../{EXPERIMENT}/{DEFAULT_VIS_DIR_NAME}/")
    args = parser.parse_args()

    root = common.OUTPUT_ROOT / EXPERIMENT
    output_dir = args.output_dir or (root / DEFAULT_VIS_DIR_NAME)

    uids = discover_uids(root, family=args.family, uid=args.uid)
    if not uids:
        print(f"No matching UIDs found under {root} (run run_test_appearance_intervention.py first).", file=sys.stderr)
        return 1

    if not args.all:
        if len(uids) > 1:
            print(f"{len(uids)} UIDs match; pass --all to visualize every one, or narrow with "
                  f"--uid/--family. Matches:", file=sys.stderr)
            for entry in uids:
                print(f"  {entry['family']}/{entry['uid']}", file=sys.stderr)
            return 1
        uids = uids[:1]

    wrote_any = False
    for entry in uids:
        provenance = load_provenance(entry["out_dir"])
        case_keys = available_case_keys(provenance)
        if not case_keys:
            print(f"[skip] {entry['family']}/{entry['uid']}: no comparison_vs_original data "
                  f"(status={provenance.get('status')})", file=sys.stderr)
            continue
        if args.case is not None:
            if args.case not in case_keys:
                print(f"[skip] {entry['family']}/{entry['uid']}: case {args.case!r} not found; "
                      f"available: {case_keys}", file=sys.stderr)
                continue
            selected_keys = [args.case]
        elif args.all_cases:
            selected_keys = case_keys
        else:
            selected_keys = case_keys[:1]

        for case_key in selected_keys:
            safe_case = case_key.replace("/", "_")
            out_path = output_dir / entry["family"] / entry["uid"] / f"{safe_case}.png"
            plot_case(provenance, entry["out_dir"], case_key, out_path)
            print(f"wrote {out_path}")
            wrote_any = True

    return 0 if wrote_any else 1


if __name__ == "__main__":
    raise SystemExit(main())
