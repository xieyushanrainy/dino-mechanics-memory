#!/usr/bin/env python3
"""One table for the whole angular sweep, ranked, with the gates applied.

Reports every arm against the deployed linear-only baseline and says plainly
which arms pass and which fail, so a single glance answers "did anything work".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Deployed linear-only expert, rigid validation (experiments/.../README.md).
BASELINE = {
    "unstable_rest_fraction": 0.4661,
    "support_margin": 1.7519,
    "false_floating_rate": 0.0336,
    "penetration_fraction": 0.0000,
    "rotation_degrees": 48.2145,
    "rest_angular_speed": 0.5029,
}
PANELS = ("floor_only", "box_single_plane", "box_edge_two_plane",
          "box_corner_three_plane")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    root = Path(args.run)

    arms = {}
    for path in sorted(root.glob("evaluation_*.json")):
        name = path.stem.replace("evaluation_", "")
        report = json.loads(path.read_text())
        angular = report.get("arms", {}).get("angular")
        if not angular:
            continue
        history = root / name / "history.json"
        correction = final_loss = None
        if history.exists():
            entries = json.loads(history.read_text())
            if entries:
                metrics = entries[-1].get("validation_metrics", {})
                correction = metrics.get("correction_size")
                final_loss = metrics.get("stability_loss")
        arms[name] = {"eval": angular, "panels": report.get("panels", {}),
                      "correction_size": correction,
                      "stability_loss": final_loss,
                      "epochs": len(entries) if history.exists() else None}

    if not arms:
        print(f"No completed arms found under {root}")
        return

    print(f"\nbaseline (deployed linear-only): "
          f"unstable {BASELINE['unstable_rest_fraction']:.4f}  "
          f"float {BASELINE['false_floating_rate']:.4f}  "
          f"rot {BASELINE['rotation_degrees']:.2f}\n")
    header = (f"{'arm':>16} {'ep':>4} {'UNSTABLE':>9} {'delta':>8} {'margin':>7} "
              f"{'float':>7} {'penet':>7} {'rot':>7} {'corr':>7} {'verdict':>9}")
    print(header)
    print("-" * len(header))

    ranked = sorted(
        arms.items(),
        key=lambda kv: kv[1]["eval"].get("unstable_rest_fraction", 9e9),
    )
    for name, row in ranked:
        e = row["eval"]
        unstable = e.get("unstable_rest_fraction", float("nan"))
        floating = e.get("false_floating_rate", float("nan"))
        delta = unstable - BASELINE["unstable_rest_fraction"]
        # The gate that matters, plus the failure mode that killed the
        # historical angular corrector (false floating 3.97% -> 15.39%).
        passed = (
            unstable < BASELINE["unstable_rest_fraction"]
            and floating <= BASELINE["false_floating_rate"] + 1e-4
            and e.get("penetration_fraction", 1.0) <= 1e-6
        )
        verdict = "PASS" if passed else ("floating" if floating >
                                         BASELINE["false_floating_rate"] + 1e-4
                                         else "no gain")
        correction = row["correction_size"]
        print(f"{name:>16} {str(row['epochs'] or '-'):>4} {unstable:>9.4f} "
              f"{delta:>+8.4f} {e.get('support_margin', float('nan')):>7.3f} "
              f"{floating:>7.4f} {e.get('penetration_fraction', float('nan')):>7.4f} "
              f"{e.get('rotation_degrees', float('nan')):>7.2f} "
              f"{correction if correction is not None else float('nan'):>7.4f} "
              f"{verdict:>9}")

    print("\ncorrection_size is the diagnostic. E7 sat at 0.0223 -> 0.0237 with an")
    print("OPEN gate (contact strength 0.645 at rest) and 85% of the gradient.")
    print("If every arm here is still ~0.02, the head does not move however it is")
    print("pushed, which implicates an optimisation barrier rather than tuning,")
    print("and refinement/projection becomes the right answer.")

    best = ranked[0]
    if best[1]["eval"].get("unstable_rest_fraction", 1.0) < BASELINE["unstable_rest_fraction"]:
        print(f"\nbest arm: {best[0]}")
        panels = best[1]["panels"]
        if panels:
            print(f"{'panel':>24} {'rot linear':>11} {'rot angular':>12}")
            for panel in PANELS:
                lin = panels.get(f"linear_only:{panel}", {})
                ang = panels.get(f"angular:{panel}", {})
                if lin or ang:
                    print(f"{panel:>24} "
                          f"{lin.get('rotation_degrees', float('nan')):>11.2f} "
                          f"{ang.get('rotation_degrees', float('nan')):>12.2f}")
    else:
        print("\nNo arm beat the baseline on unstable_rest_fraction.")


if __name__ == "__main__":
    main()
