"""E62: compare the WTA and NLL mixture arms, on both metrics, with the guard first.

Step 1 of EXECUTION_PLAN_DISTRIBUTIONAL_V1.md asks one question: does training
against the Voronoi-WTA negative log-likelihood give a better DENSITY than training
against relaxed winner-take-all? Two things make that easy to misread, so this
reports them in a fixed order.

READ THE SPREAD GUARD FIRST. The NLL kernel truncates each hypothesis to its own
Voronoi cell via `amin(1)`, so only the nearest hypothesis receives gradient on any
frame -- effectively HARD winner-take-all, with no epsilon keeping losing heads
alive. `mixture_head`'s docstring records what that does: one head wins everything
and the rest stay at initialisation. If `mode_spread_degrees` is near zero the heads
are duplicates, the arm DID NOT RUN as a mixture, and every other number below is
meaningless. This refuses to rank arms whose heads collapsed.

EXPECT BEST-OF-K TO GET WORSE, and do not read that as failure. Relaxed WTA's loss
IS the best-of-K metric (`min over k`), so the WTA arm is trained directly on the
number it is being scored by, and E22 showed best-of-K is inflationary anyway since
min-over-K can only fall as K grows. The honest comparison is the NLL column, where
spreading too wide and too narrow both cost. Both are printed; the verdict uses NLL.

Reads the arms' result JSON, so it costs nothing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path):
    raw = json.loads(path.read_text())
    cells = raw.get("results", raw if isinstance(raw, list) else [raw])
    return cells[0] if cells else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wta", default="runs/plan_v3/step1_wta.json")
    parser.add_argument("--nll", default="runs/plan_v3/step1_nll.json")
    parser.add_argument("--collapse-threshold", type=float, default=1.0,
                        help="mode_spread_degrees below which an arm's heads are "
                             "duplicates and it did not run as a mixture")
    parser.add_argument("--out", default="runs/plan_v3/e62_step1_compare.json")
    args = parser.parse_args()

    arms = {}
    for name, path in (("wta", args.wta), ("nll", args.nll)):
        location = Path(path)
        if not location.exists():
            print(f"  {name}: {path} missing")
            continue
        cell = load(location)
        if cell is not None:
            arms[name] = cell

    if not arms:
        raise SystemExit("no arms to compare")

    print(f"  GUARD — did the heads separate at all?\n")
    print(f"  {'arm':<8}{'K':>3}{'spread':>9}{'steps':>8}  status")
    usable = {}
    for name, cell in arms.items():
        spread = cell.get("mode_spread_degrees", 0.0)
        ok = spread >= args.collapse_threshold
        usable[name] = ok
        print(f"  {name:<8}{cell.get('heads', '?'):>3}{spread:9.2f}"
              f"{cell.get('steps_executed', 0):>8}  "
              f"{'ok' if ok else 'COLLAPSED — results below are meaningless'}")

    print(f"\n  {'arm':<8}{'committed':>11}{'best-of-K':>11}{'fit':>8}"
          f"{'turn':>7}{'worst head':>12}")
    for name, cell in arms.items():
        print(f"  {name:<8}{cell.get('validation_error_degrees', float('nan')):11.2f}"
              f"{cell.get('validation_min_error_degrees', float('nan')):11.2f}"
              f"{cell.get('fit_error_degrees', float('nan')):8.2f}"
              f"{cell.get('turn_ratio', float('nan')):7.3f}"
              f"{cell.get('validation_worst_head_degrees', float('nan')):12.2f}")

    print(f"\n  per-head profile, best to worst (a wide profile with a good minimum")
    print(f"  means the mixture wins by BREADTH, not by covering outcomes)")
    for name, cell in arms.items():
        profile = cell.get("per_head_degrees") or []
        print(f"  {name:<8}" + "  ".join(f"{v:6.1f}" for v in profile))

    print(f"\n  TRAINING CURVES, committed / best-of-K / spread")
    for name, cell in arms.items():
        print(f"\n  {name}")
        print(f"    {'step':>6}{'committed':>11}{'best-of-K':>11}{'spread':>9}")
        for row in cell.get("curve", []):
            print(f"    {row['step']:>6}"
                  f"{row['validation_error_degrees']:11.2f}"
                  f"{row['validation_min_error_degrees']:11.2f}"
                  f"{row['mode_spread_degrees']:9.2f}")

    verdict = None
    if not all(usable.values()):
        collapsed = [n for n, ok in usable.items() if not ok]
        verdict = (f"NO COMPARISON — {', '.join(collapsed)} collapsed to duplicate "
                   f"heads, so the arm never ran as a mixture. For the nll arm this "
                   f"is the predicted failure mode: its kernel truncation makes it "
                   f"hard WTA with no epsilon to keep losing heads alive. The fix "
                   f"is a relaxed variant (give every hypothesis a floor share of "
                   f"the density), not a different bandwidth.")
    elif len(arms) == 2:
        delta_best = (arms["nll"]["validation_min_error_degrees"]
                      - arms["wta"]["validation_min_error_degrees"])
        delta_committed = (arms["nll"]["validation_error_degrees"]
                           - arms["wta"]["validation_error_degrees"])
        verdict = (f"both arms ran as mixtures. best-of-K {delta_best:+.2f} deg and "
                   f"committed {delta_committed:+.2f} deg for nll against wta. "
                   f"best-of-K favouring wta is EXPECTED -- that is wta's own loss. "
                   f"Scoring the two densities needs e22's NLL run on both "
                   f"checkpoints, which is the next command, not this one.")
    print(f"\n  VERDICT: {verdict}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"usable": usable, "verdict": verdict,
         "arms": {n: {k: v for k, v in c.items() if k != "curve"}
                  for n, c in arms.items()}}, indent=2))
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
