#!/usr/bin/env python3
"""Visualize the generated trajectory "paths" from Experiment C (autoregressive
rollout): for one (uid, environment, rollout) case, plots each method's
predicted center-of-mass path against ground truth, plus the per-frame error
curves already computed by run_test_autoregressive_rollout.py.

Torch-free: reads only the *_trajectory.npz files (saved via
common.save_renderer_npz, so this needs no model/harness) and provenance.json
(for the already-computed per-frame metrics and chunk-restart frame indices)
that run_test_autoregressive_rollout.py already wrote. Does not modify
anything under runs/ -- it only reads existing output and writes new PNGs
into a `_visualizations` subfolder alongside it.

Usage (from this directory):
    # One specific case
    python3 visualize_autoregressive_rollout.py --uid <uid> --environment box --rollout 1

    # Every case actually found on disk (auto-discovered, tolerant of a
    # mixed/stale set of rollout indices from earlier runs)
    python3 visualize_autoregressive_rollout.py --all

    # Restrict --all to specific families/environments/methods, or change
    # where PNGs are written
    python3 visualize_autoregressive_rollout.py --all --environment box --output-dir /tmp/plots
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

EXPERIMENT = "autoregressive_rollout"
METHOD_ORDER = ("ground_truth", "one_shot", "teacher_forced", "fixed_reference", "re_anchored")
METHOD_COLORS = {
    "ground_truth": "black",
    "one_shot": "tab:blue",
    "teacher_forced": "tab:green",
    "fixed_reference": "tab:orange",
    "re_anchored": "tab:red",
}
METHOD_STYLES = {"ground_truth": {"linestyle": "--", "linewidth": 2.4, "zorder": 5}}
DEFAULT_VIS_DIR_NAME = "_visualizations"


def discover_cases(root: Path, *, family: str = None, environment: str = None,
                    uid: str = None, rollout: int = None) -> list[dict]:
    """Scan runs/.../autoregressive_rollout/<family>/<uid>/<environment>/rollout_XX/
    for any directory containing at least ground_truth_trajectory.npz and
    provenance.json -- deliberately filesystem-driven (not selection.json-
    driven) so this still works against older runs made under a different
    rollout selection than the one currently frozen."""
    cases = []
    if not root.is_dir():
        return cases
    for family_dir in sorted(root.iterdir()):
        if not family_dir.is_dir() or family_dir.name == DEFAULT_VIS_DIR_NAME:
            continue
        if family is not None and family_dir.name != family:
            continue
        for uid_dir in sorted(family_dir.iterdir()):
            if uid is not None and uid_dir.name != uid:
                continue
            for env_dir in sorted(uid_dir.iterdir()):
                if environment is not None and env_dir.name != environment:
                    continue
                for rollout_dir in sorted(env_dir.iterdir()):
                    if not rollout_dir.name.startswith("rollout_"):
                        continue
                    try:
                        rollout_index = int(rollout_dir.name.split("_")[1])
                    except (IndexError, ValueError):
                        continue
                    if rollout is not None and rollout_index != rollout:
                        continue
                    if not (rollout_dir / "provenance.json").is_file():
                        continue
                    if not (rollout_dir / "ground_truth_trajectory.npz").is_file():
                        continue
                    cases.append({
                        "family": family_dir.name, "uid": uid_dir.name,
                        "environment": env_dir.name, "rollout": rollout_index,
                        "case_dir": rollout_dir,
                    })
    return cases


def load_case(case_dir: Path) -> tuple[dict, dict]:
    """Returns (trajectories, provenance). trajectories: {method: {"positions":
    [T,N,3], "active": [T,N]}} for every *_trajectory.npz actually present."""
    provenance = json.loads((case_dir / "provenance.json").read_text())
    trajectories = {}
    for method in METHOD_ORDER:
        npz_path = case_dir / f"{method}_trajectory.npz"
        if not npz_path.is_file():
            continue
        with np.load(npz_path) as data:
            trajectories[method] = {
                "positions": data["point_positions"][0],  # [T,N,3]
                "active": data["point_active"][0],  # [T,N]
            }
    return trajectories, provenance


def com_path(positions: np.ndarray, active: np.ndarray) -> np.ndarray:
    """[T,N,3],[T,N] -> [T,3] masked center-of-mass per frame."""
    return common.masked_com(positions, active)


def plot_case(trajectories: dict, provenance: dict, out_path: Path) -> None:
    metrics_by_method = provenance.get("metrics_by_method", {})
    restarts = provenance.get("restart_frame_indices", [])
    radius = provenance.get("radius")
    methods_present = [m for m in METHOD_ORDER if m in trajectories]
    methods_failed = [
        m for m in METHOD_ORDER
        if m not in trajectories and isinstance(metrics_by_method.get(m), dict)
        and "error" in metrics_by_method[m]
    ]

    coms = {m: com_path(trajectories[m]["positions"], trajectories[m]["active"]) for m in methods_present}

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ax_top, ax_height, ax_point_err, ax_com_err = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Top-down path (X vs Y) ---
    for method in methods_present:
        com = coms[method]
        style = {"color": METHOD_COLORS.get(method, None), **METHOD_STYLES.get(method, {})}
        ax_top.plot(com[:, 0], com[:, 1], label=method, **style)
        ax_top.scatter([com[0, 0]], [com[0, 1]], color=style["color"], marker="o", s=40, zorder=6)
        ax_top.scatter([com[-1, 0]], [com[-1, 1]], color=style["color"], marker="s", s=40, zorder=6)
    ax_top.set_title("Top-down path (center of mass), o=start s=end")
    ax_top.set_xlabel("x (m)")
    ax_top.set_ylabel("y (m)")
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.legend(fontsize=8, loc="best")

    # --- Height vs frame ---
    for method in methods_present:
        com = coms[method]
        style = {"color": METHOD_COLORS.get(method, None), **METHOD_STYLES.get(method, {})}
        ax_height.plot(np.arange(len(com)), com[:, 2], label=method, **style)
    for frame in restarts:
        ax_height.axvline(frame, color="grey", linestyle=":", linewidth=0.8)
    ax_height.set_title("Height (z) vs frame; dotted = chunk restarts")
    ax_height.set_xlabel("frame")
    ax_height.set_ylabel("z (m)")

    # --- Radius-normalised point error vs frame (already computed, per method) ---
    for method in methods_present:
        if method == "ground_truth":
            continue
        series = metrics_by_method.get(method, {}).get("radius_normalised_point_error")
        if series is None:
            continue
        ax_point_err.plot(np.arange(len(series)), series, color=METHOD_COLORS.get(method), label=method)
    for frame in restarts:
        ax_point_err.axvline(frame, color="grey", linestyle=":", linewidth=0.8)
    ax_point_err.set_title("Radius-normalised point error vs ground truth")
    ax_point_err.set_xlabel("frame")
    ax_point_err.set_ylabel("error / radius")
    ax_point_err.legend(fontsize=8, loc="best")

    # --- COM error vs frame (already computed, per method) ---
    for method in methods_present:
        if method == "ground_truth":
            continue
        series = metrics_by_method.get(method, {}).get("com_error")
        if series is None:
            continue
        ax_com_err.plot(np.arange(len(series)), series, color=METHOD_COLORS.get(method), label=method)
    for frame in restarts:
        ax_com_err.axvline(frame, color="grey", linestyle=":", linewidth=0.8)
    ax_com_err.set_title("Center-of-mass error vs ground truth")
    ax_com_err.set_xlabel("frame")
    ax_com_err.set_ylabel("||com - com_gt|| / radius")
    ax_com_err.legend(fontsize=8, loc="best")

    route_name = provenance.get("route_one_shot", metrics_by_method.get("one_shot", {}).get("route_name", "?"))
    title = (
        f"{provenance.get('case_id', '?')}  |  route={route_name}  radius={radius:.3f}m"
        if isinstance(radius, (int, float)) else f"{provenance.get('case_id', '?')}  |  route={route_name}"
    )
    if methods_failed:
        title += f"\nfailed methods (no trajectory saved): {', '.join(methods_failed)}"
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uid")
    parser.add_argument("--family", choices=("soft", "rigid"))
    parser.add_argument("--environment", choices=("floor", "box"))
    parser.add_argument("--rollout", type=int)
    parser.add_argument("--all", action="store_true", help="Visualize every case found on disk matching the filters above")
    parser.add_argument("--output-dir", type=Path, default=None,
                         help=f"Defaults to runs/.../{EXPERIMENT}/{DEFAULT_VIS_DIR_NAME}/")
    parser.add_argument("--output", type=Path, default=None,
                         help="Exact output PNG path for a single case (ignored with --all)")
    args = parser.parse_args()

    root = common.OUTPUT_ROOT / EXPERIMENT
    output_dir = args.output_dir or (root / DEFAULT_VIS_DIR_NAME)

    cases = discover_cases(root, family=args.family, environment=args.environment,
                            uid=args.uid, rollout=args.rollout)
    if not cases:
        print(f"No matching cases found under {root} (run run_test_autoregressive_rollout.py first).", file=sys.stderr)
        return 1

    if not args.all:
        if len(cases) > 1:
            print(f"{len(cases)} cases match; pass --all to visualize every one, or narrow with "
                  f"--uid/--family/--environment/--rollout. Matches:", file=sys.stderr)
            for case in cases:
                print(f"  {case['family']}/{case['uid']}/{case['environment']}/rollout_{case['rollout']:02d}", file=sys.stderr)
            return 1
        cases = cases[:1]

    for case in cases:
        trajectories, provenance = load_case(case["case_dir"])
        if args.output is not None and not args.all:
            out_path = args.output
        else:
            out_path = output_dir / case["family"] / case["uid"] / case["environment"] / f"rollout_{case['rollout']:02d}.png"
        plot_case(trajectories, provenance, out_path)
        print(f"wrote {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
