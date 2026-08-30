#!/usr/bin/env python3
"""Summarise the integrated angular-velocity sweep.

Reports rotation error, but leads with the angular-dynamics diagnostics, because
rotation error alone cannot distinguish "learned to rotate" from "learned a
better constant". The question this experiment asks is whether predicted
per-step angular speed acquires the target's decaying profile.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ("control", "omega", "omega_angular")
IDENTITY_HEDGE = "target_magnitude_degrees"


def load(run: Path, arm: str, seed: int) -> dict | None:
    path = run / arm / f"seed{seed}" / "history.json"
    if not path.exists():
        path = run / arm / "history.json"
    if not path.exists():
        return None
    history = json.loads(path.read_text())
    if not history:
        return None
    best = min(history, key=lambda e: e["validation"])
    return {
        "epochs": len(history),
        "best_epoch": best["epoch"],
        "best": best["validation_metrics"],
        "final": history[-1]["validation_metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", default=None,
                        help="also write a machine-readable report here")
    args = parser.parse_args()
    run = Path(args.run)

    rows = {arm: load(run, arm, args.seed) for arm in ARMS}
    if args.json:
        report = {
            "run": str(run),
            "seed": args.seed,
            "arms": {
                arm: (
                    None if row is None else {
                        "epochs": row["epochs"],
                        "best_epoch": row["best_epoch"],
                        "best": row["best"],
                        "final": row["final"],
                    }
                )
                for arm, row in rows.items()
            },
        }
        control = rows.get("control")
        if control:
            report["deltas_vs_control_degrees"] = {
                arm: (control["best"]["rotation_geodesic_degrees"]
                      - row["best"]["rotation_geodesic_degrees"])
                for arm, row in rows.items() if row and arm != "control"
            }
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.json}")
    if not any(rows.values()):
        print(f"No arm histories found under {run}")
        return

    print(f"{'arm':>16} {'ep':>4} {'best':>5} {'rot deg':>9} {'pred mag':>9} "
          f"{'step speed':>11} {'target':>8} {'gate last10':>12}")
    print("-" * 82)
    hedge = None
    for arm, row in rows.items():
        if row is None:
            print(f"{arm:>16}   (not run)")
            continue
        m = row["best"]
        hedge = m.get(IDENTITY_HEDGE, hedge)
        print(f"{arm:>16} {row['epochs']:>4} {row['best_epoch']:>5} "
              f"{m['rotation_geodesic_degrees']:>9.2f} "
              f"{m['predicted_magnitude_degrees']:>9.2f} "
              f"{m.get('predicted_step_speed', float('nan')):>11.2f} "
              f"{m.get('target_step_speed', float('nan')):>8.2f} "
              f"{m.get('omega_gate_last10', float('nan')):>12.3f}")

    if hedge is not None:
        print(f"\nidentity hedge (predict no rotation) = {hedge:.2f} deg")
        for arm, row in rows.items():
            if row and row["best"]["rotation_geodesic_degrees"] > hedge:
                print(f"  WARNING: {arm} is worse than predicting no rotation")

    print("\nthe question this experiment asks:")
    print("  Does predicted_step_speed approach target_step_speed, and does")
    print("  gate_last10 fall well below gate at the start? A lower rotation")
    print("  error with a still-flat step speed means a better constant was")
    print("  found, not angular dynamics -- report it as such.")

    control = rows.get("control")
    for arm in ("omega", "omega_angular"):
        row = rows.get(arm)
        if control and row:
            delta = (control["best"]["rotation_geodesic_degrees"]
                     - row["best"]["rotation_geodesic_degrees"])
            print(f"\n  {arm} vs control: {delta:+.2f} deg "
                  f"({'better' if delta > 0 else 'worse'})")


if __name__ == "__main__":
    main()
