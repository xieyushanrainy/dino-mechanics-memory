#!/usr/bin/env python3
"""What is done, what is partial, what has not started — for a restarted lab.

A stage is a loop over independent cells. This reports each one so a session
resumed after a machine restart can see what remains without reading logs.

A cell counts as DONE only if its result file exists, parses as JSON, and
carries `complete: true`. All three, because an interrupted run in this project
once wrote `results: []` and an existence-only check then skipped that cell
permanently. Anything that fails a test is reported as rerunnable, not done.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def cell_state(cells: Path, name: str) -> dict:
    """Each cell owns a directory: results.json plus its own checkpoints/."""
    home = cells / name
    result = home / "results.json"
    checkpoints = home / "checkpoints"
    if result.is_file():
        try:
            payload = json.loads(result.read_text())
        except json.JSONDecodeError:
            return {"state": "CORRUPT", "detail": "result file does not parse"}
        if payload.get("complete") is True:
            rows = payload.get("results", [])
            row = rows[0] if rows else {}
            detail = ", ".join(
                f"{key} {row[key]:.2f}" for key in
                ("validation_error_degrees", "validation_min_error_degrees",
                 "mode_spread_degrees")
                if isinstance(row.get(key), (int, float))
            )
            return {"state": "DONE", "detail": detail or "complete"}
        return {"state": "INCOMPLETE",
                "detail": "no complete flag; will rerun"}

    # No result yet: has it started? The in-cell checkpoint says how far.
    for candidate in sorted(checkpoints.glob("*.pt")):
        try:
            state = torch.load(candidate, map_location="cpu", weights_only=False)
        except Exception as error:
            return {"state": "PARTIAL",
                    "detail": f"unreadable checkpoint ({type(error).__name__})"}
        return {"state": "PARTIAL", "detail": f"resumes from step {state.get('step')}"}
    return {"state": "PENDING", "detail": "not started"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage_dir", type=Path,
                        help="runs/<stage> directory")
    parser.add_argument("--cells", default=None,
                        help="comma-separated expected cell names; omit to "
                             "report only what is already on disk")
    args = parser.parse_args()

    cells = args.stage_dir / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    names = (
        [n for n in args.cells.split(",") if n] if args.cells
        else sorted(p.name for p in cells.iterdir() if p.is_dir())
    )
    if not names:
        print(f"  no cells found under {args.stage_dir}")
        return

    print(f"\n  {args.stage_dir}")
    print(f"  {'cell':>22}  {'state':>10}  detail")
    print(f"  {'-'*22}  {'-'*10}  {'-'*44}")
    counts = {}
    for name in names:
        info = cell_state(cells, name)
        counts[info["state"]] = counts.get(info["state"], 0) + 1
        print(f"  {name:>22}  {info['state']:>10}  {info['detail']}")
    summary = "  ".join(f"{state} {count}" for state, count in sorted(counts.items()))
    print(f"\n  {summary}")
    remaining = sum(c for s, c in counts.items() if s != "DONE")
    if remaining:
        print(f"  {remaining} cell(s) remaining -- re-run the stage launcher to "
              f"continue.\n")
    else:
        print("  stage complete.\n")


if __name__ == "__main__":
    main()
