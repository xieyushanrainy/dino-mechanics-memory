"""E54: is a training arm improving, or wandering? Fit a slope with an interval.

Written after misreading the same curve four times in one session. The trap is
specific and worth stating, because any arm run through `e15_mixture_head` has
it: the validation set is a FIXED 64 episodes, so the +-0.5 deg swings between
checkpoints are real movement in the model, not sampling noise -- which makes
them look like signal. What makes them unreadable is batch size 1 with gradients
clipped to norm 1.0, so every step is a unit step in the direction of whichever
single episode came up. Four consecutive checkpoints sample a random walk.

Two reads are reliable on this setup, and this probe is the first:
  - a slope with a standard error over all checkpoints (here);
  - two arms compared at matched steps, where common-mode wander cancels
    (the paired A/B in PLAN_V3_MAGNITUDE_TERM_RESULTS_V1.md section 3).

Applied to the control arm over 12 checkpoints, step 500-6000: slope -0.082 deg
per 1000 steps at t = -0.99, mean 40.01 against the trunk's 40.08. No trend. The
step-3000 reading of 39.27 that prompted the extension was the minimum of twelve
samples, not a level.

Reads the run logs rather than the checkpoints, so it costs nothing and can be
run mid-flight.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

steps, vals, turns = [], [], []
row = re.compile(r"step\s+(\d+)\s+fit\s+([\d.]+)\s+val\s+([\d.]+)\s+val-best\s+([\d.]+)\s+turn\s+([\d.]+)")
for name in ("ab_3000.log", "base_ext.log"):
    text = Path(f"runs/plan_v3/{name}").read_text()
    if name == "ab_3000.log":
        # The control arm's section only. The log also holds "=== ARM base EXIT",
        # so split on the header with its colon, not the bare name.
        text = text.split("=== ARM base :")[1].split("=== ARM base EXIT")[0]
    for m in row.finditer(text):
        steps.append(int(m.group(1))); vals.append(float(m.group(3)))
        turns.append(float(m.group(5)))

order = np.argsort(steps)
steps = np.array(steps)[order]; vals = np.array(vals)[order]; turns = np.array(turns)[order]
ref = json.loads(Path("runs/plan_v3/step0_reference.json").read_text())

print(f"  control arm, {len(steps)} checkpoints, plain objective at lr 3e-5")
print(f"  trunk reference (step 0): {ref['validation_error_degrees']:.2f} deg, "
      f"turn {ref['turn_ratio']:.3f}\n")
print("  " + "  ".join(f"{s}" for s in steps))
print("  " + "  ".join(f"{v:.2f}" for v in vals))

n = len(steps)

def trend(series, name, unit, reference):
    slope, intercept = np.polyfit(steps, series, 1)
    residual = series - (slope * steps + intercept)
    se = float(np.sqrt((residual**2).sum() / max(n - 2, 1)
                       / ((steps - steps.mean())**2).sum()))
    t = slope / se if se else float("nan")
    per1000 = slope * 1000
    print(f"\n  === {name} ===")
    print(f"  mean {series.mean():.3f} {unit}  (trunk {reference:.3f}, "
          f"difference {series.mean() - reference:+.3f})")
    print(f"  spread across checkpoints: sd {series.std(ddof=1):.3f}, "
          f"range {series.min():.3f}-{series.max():.3f}")
    print(f"  slope {per1000:+.4f} {unit}/1000 steps, se {se * 1000:.4f}, "
          f"t {t:+.2f}")
    print(f"  95% interval {per1000 - 1.96 * se * 1000:+.4f} to "
          f"{per1000 + 1.96 * se * 1000:+.4f}")
    direction = ("DOWN, distinguishable from wander" if t < -2 else
                 "UP, distinguishable from wander" if t > 2 else
                 "no trend distinguishable from wander")
    print(f"  -> {direction}")
    return {"slope_per_1000": per1000, "se_per_1000": se * 1000, "t": t,
            "mean": float(series.mean()), "sd": float(series.std(ddof=1)),
            "trend": direction}

error = trend(vals, "validation error", "deg", ref["validation_error_degrees"])
turn = trend(turns, "turn ratio", "", ref["turn_ratio"])

# The last-four vs first-four comparison I kept making by eye, done properly.
half = n // 2
a, b = vals[:half], vals[-half:]
pooled = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
print(f"\n  === the halves comparison, with an interval ===")
print(f"  first {len(a)} checkpoints {a.mean():.2f}, last {len(b)} {b.mean():.2f}, "
      f"difference {b.mean() - a.mean():+.2f} +- {1.96 * pooled:.2f} (95%)")
print(f"  -> {'a real difference' if abs(b.mean() - a.mean()) > 1.96 * pooled else 'NOT distinguishable from zero'}")
Path("runs/plan_v3/control_drift.json").write_text(
    __import__("json").dumps({"checkpoints": int(n),
                              "steps": [int(x) for x in steps],
                              "validation": error, "turn": turn}, indent=2))
print(f"\n  wrote runs/plan_v3/control_drift.json")
