#!/usr/bin/env python3
"""Summarise E15 / R2a: does a K-way head escape the 43-45 deg plateau?

Reads the result in the order the question demands rather than as a flat table.
The collapse check comes first and can void the run: winner-take-all training
routinely degenerates into K copies of one head, and when it does, a flat
best-of-K is evidence of nothing at all. Only once the heads are shown to have
separated does the error comparison mean anything.

The headline is best-of-K against the SINGLE-HEAD control, not against the
mixture's own committed pose. The committed pose is expected to stay near the
plateau -- it is a chordal mean, and a mean is the thing under suspicion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Predicting no rotation at all scores the mean target magnitude. Any arm above
# this line is worse than doing nothing, whatever its best-of-K says.
IDENTITY_HEDGE_DEGREES = 54.93
# E8's measured irreducible spread from two observed frames. No head, and no
# mixture, can go below this; a best-of-K approaching it means the mixture has
# recovered essentially all the addressable error.
IRREDUCIBLE_DEGREES = 18.6
# Below this the K heads are duplicates and winner-take-all never ran.
COLLAPSE_DEGREES = 1.0


def load(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    rows = payload.get("results", [])
    if not rows:
        raise SystemExit(f"{path} has no results (interrupted before the first cell?)")
    return sorted(rows, key=lambda r: r["heads"])


def trend(curve: list[dict], key: str) -> str:
    """Whether a metric was still moving when the budget ended."""
    if len(curve) < 3:
        return "too short to say"
    last, previous = curve[-1].get(key), curve[-3].get(key)
    if last is None or previous is None:
        return "not recorded"
    change = previous - last
    if abs(change) < 0.05:
        return "flat"
    return f"{'still falling' if change > 0 else 'rising'} ({change:+.2f} deg)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path,
                        help="e15_mixture_head.json (lab) or results.json (local)")
    # Without this the verdict is not entitled to an opinion: min-over-K is a
    # biased statistic, and only the null curve says how much of the gain is
    # order statistics rather than learning.
    parser.add_argument("--null", type=Path, default=None,
                        help="null_control.json from e15_null_control.py")
    args = parser.parse_args()
    rows = load(args.results)
    control = next((r for r in rows if r["heads"] == 1), None)

    print(f"\nE15 / R2a  --  {args.results}")
    print(f"  identity hedge {IDENTITY_HEDGE_DEGREES:.2f} deg   "
          f"irreducible floor {IRREDUCIBLE_DEGREES:.2f} deg (E8)\n")

    print(f"  {'K':>3}  {'spread':>7}  {'committed':>9}  {'best-of-K':>9}  "
          f"{'fit':>7}  {'passes':>7}  {'stop':>12}")
    print(f"  {'-'*3}  {'-'*7}  {'-'*9}  {'-'*9}  {'-'*7}  {'-'*7}  {'-'*12}")
    for row in rows:
        print(f"  {row['heads']:>3}  {row['mode_spread_degrees']:>7.2f}  "
              f"{row['validation_error_degrees']:>9.2f}  "
              f"{row['validation_min_error_degrees']:>9.2f}  "
              f"{row['fit_error_degrees']:>7.2f}  "
              f"{row['passes_per_episode']:>7.1f}  {row['stop_reason']:>12}")

    print("\n  spread    = mean pairwise geodesic between the K heads")
    print("  committed = chordal mean of the K heads (the single pose it commits to)")
    print("  best-of-K = the head closest to the target (the hypothesis test)")

    # 1. Did the experiment run at all?
    print("\n  COLLAPSE CHECK")
    live = []
    for row in rows:
        if row["heads"] == 1:
            continue
        spread = row["mode_spread_degrees"]
        if spread < COLLAPSE_DEGREES:
            print(f"    K={row['heads']}: COLLAPSED (spread {spread:.2f} deg) -- "
                  f"the heads are duplicates, this cell tested nothing")
        else:
            live.append(row)
            print(f"    K={row['heads']}: heads separated (spread {spread:.2f} deg)")
    if not live:
        raise SystemExit(
            "\n  VERDICT: inconclusive. Every mixture cell collapsed, so the run "
            "does not bear on mean collapse either way.\n"
            "  Try a larger --epsilon (more gradient to the losing heads) or a "
            "larger init_scale in MixtureKabschRotation."
        )

    # 2. Only now is the comparison meaningful.
    if control is None:
        raise SystemExit("\n  no K=1 control in this file; rerun including 1 in --heads")

    baseline = control["validation_error_degrees"]
    print(f"\n  AGAINST THE SINGLE-HEAD CONTROL ({baseline:.2f} deg)")
    gains = []
    for row in live:
        gain = baseline - row["validation_min_error_degrees"]
        share = gain / max(baseline - IRREDUCIBLE_DEGREES, 1e-6)
        gains.append((row["heads"], gain))
        print(f"    K={row['heads']}: best-of-K {row['validation_min_error_degrees']:.2f} "
              f"({gain:+.2f} deg, {share:+.0%} of the addressable {baseline - IRREDUCIBLE_DEGREES:.1f})")

    print("\n  STILL MOVING AT THE BUDGET?")
    for row in rows:
        print(f"    K={row['heads']}: best-of-K {trend(row['curve'], 'validation_min_error_degrees')}"
              f", committed {trend(row['curve'], 'validation_error_degrees')}")

    # 3. Against the null: what would jitter of the same width have bought?
    null = None
    if args.null is not None and args.null.is_file():
        null = json.loads(args.null.read_text())
        print("\n  AGAINST THE NULL (random jitter at matched spread)")
        for row in live:
            spread = row["mode_spread_degrees"]
            nearest = min(null["curve"],
                          key=lambda c: abs(c["spread_degrees"] - spread))
            margin = nearest["best_of_k_degrees"] - row["validation_min_error_degrees"]
            print(f"    K={row['heads']}: spread {spread:.1f} -> jitter null "
                  f"{nearest['best_of_k_degrees']:.2f} "
                  f"(at spread {nearest['spread_degrees']:.1f}); "
                  f"mixture is {margin:+.2f} deg vs the null")
            row["_null_margin"] = margin
    else:
        print("\n  NO NULL CONTROL SUPPLIED -- pass --null to make the verdict "
              "meaningful.\n  min-over-K is biased; a gain over the single head "
              "is not by itself evidence.")

    # 4. A dose-response in K is the strong form of the evidence.
    print("\n  VERDICT")
    best = max(gains, key=lambda g: g[1])
    margins = [r.get("_null_margin") for r in live if "_null_margin" in r]
    if null is not None and margins and max(margins) < 1.0:
        print("    ARTEFACT. Best-of-K does not beat random jitter of the same")
        print("    spread, so the gain over the single head is order statistics,")
        print("    not learned structure. R2a does NOT support mean collapse.")
        return
    if null is not None and margins:
        print(f"    Clears the jitter null by {max(margins):.2f} deg, so the")
        print("    diversity is structured rather than merely wide.")
    monotone = len(gains) > 1 and all(
        gains[i][1] <= gains[i + 1][1] + 0.2 for i in range(len(gains) - 1)
    )
    if best[1] < 1.0:
        print("    Mean collapse is NOT the mechanism. Best-of-K is within 1 deg of a")
        print("    single head even though the heads separated, so the plateau is not")
        print("    a model averaging over modes. Do NOT build R2b on this evidence;")
        print("    R1 (direct pose head, SVD out of the training graph) is the")
        print("    remaining candidate and is untested.")
    elif monotone and len(gains) > 2:
        print(f"    Mean collapse CONFIRMED, with dose-response: best-of-K improves")
        print(f"    monotonically with K, up to {best[1]:.2f} deg at K={best[0]}.")
        print("    That is what a multimodal target looks like. R2b (generative head")
        print("    over the horizon) is justified.")
    else:
        print(f"    Mean collapse SUPPORTED: {best[1]:.2f} deg at K={best[0]}, but without")
        print("    a clean dose-response across K. Worth confirming with more K values")
        print("    and a second seed before committing to R2b.")
    print("    Note: the committed pose staying near the plateau is expected and is")
    print("    part of the signature, not a contradiction.\n")


if __name__ == "__main__":
    main()
