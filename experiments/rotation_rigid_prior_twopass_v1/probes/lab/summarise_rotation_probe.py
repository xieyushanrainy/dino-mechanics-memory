#!/usr/bin/env python3
"""Summarise the rotation 2x2 probe.

Reports the factorial decomposition rather than a flat ranking: the loss
factor (chordal vs baseline) and the architecture factor (omega residual vs
absolute) are independent, so their main effects and interaction are what the
run is for. Loss totals are comparable only within a loss family, so the
geodesic error carries the comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Predicting no rotation at all scores the mean target magnitude. Any arm
# above this line is worse than doing nothing.
IDENTITY_HEDGE_DEGREES = 54.93

ARMS = ("baseline", "chordal", "omega_residual", "chordal_residual")
GEODESIC = "rotation_geodesic_degrees"


def load(run: Path, arm: str, seed: int) -> dict | None:
    # The lab launcher writes e4_<arm>/seed<N>/, the local E4 sweep writes
    # e4_<arm>/ directly. Accept either so one summariser serves both.
    path = run / f"e4_{arm}" / f"seed{seed}" / "history.json"
    if not path.exists():
        path = run / f"e4_{arm}" / "history.json"
    if not path.is_file():
        return None
    history = json.loads(path.read_text())
    if not history:
        return None
    best = min(history, key=lambda e: e["validation"])
    return {
        "epochs": len(history),
        "best_epoch": best["epoch"],
        "geodesic": best["validation_metrics"][GEODESIC],
        "final_geodesic": history[-1]["validation_metrics"][GEODESIC],
        "predicted": best["validation_metrics"]["predicted_magnitude_degrees"],
        "target": best["validation_metrics"]["target_magnitude_degrees"],
        "validation": best["validation"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/probes_rotation_v1_lab")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run = Path(args.run)
    rows = {arm: load(run, arm, args.seed) for arm in ARMS}
    present = {arm: row for arm, row in rows.items() if row}
    if not present:
        print(f"No arm histories found under {run}")
        return

    header = f"{'arm':18s}{'ep':>4s}{'best':>6s}{'geodesic':>10s}{'final':>8s}{'pred_mag':>10s}{'val':>9s}"
    print(header)
    print("-" * len(header))
    for arm, row in present.items():
        print(
            f"{arm:18s}{row['epochs']:4d}{row['best_epoch']:6d}"
            f"{row['geodesic']:10.2f}{row['final_geodesic']:8.2f}"
            f"{row['predicted']:10.2f}{row['validation']:9.3f}"
        )
    target = next(iter(present.values()))["target"]
    print(f"\nidentity hedge {IDENTITY_HEDGE_DEGREES:.2f} deg | target magnitude {target:.2f} deg")
    for arm, row in present.items():
        if row["geodesic"] >= IDENTITY_HEDGE_DEGREES:
            print(f"  WARNING: {arm} ({row['geodesic']:.2f}) is worse than predicting no rotation")

    def effect(lo: str, hi: str) -> float | None:
        if rows[lo] and rows[hi]:
            return rows[lo]["geodesic"] - rows[hi]["geodesic"]
        return None

    print("\nmain effects on geodesic error (positive = the change helped)")
    pairs = (
        ("chordal loss, absolute", "baseline", "chordal"),
        ("chordal loss, residual", "omega_residual", "chordal_residual"),
        ("omega residual, baseline loss", "baseline", "omega_residual"),
        ("omega residual, chordal loss", "chordal", "chordal_residual"),
    )
    for label, lo, hi in pairs:
        value = effect(lo, hi)
        print(f"  {label:32s}{'n/a' if value is None else f'{value:+8.2f} deg'}")

    if all(rows[arm] for arm in ARMS):
        interaction = (
            (rows["baseline"]["geodesic"] - rows["omega_residual"]["geodesic"])
            - (rows["chordal"]["geodesic"] - rows["chordal_residual"]["geodesic"])
        )
        print(f"  {'interaction':32s}{interaction:+8.2f} deg")
        print("\n  A near-zero interaction means the two factors are independent and the")
        print("  better single factor is the one to keep; a large one means they only")
        print("  work together, so neither single-factor result generalises.")


if __name__ == "__main__":
    main()
