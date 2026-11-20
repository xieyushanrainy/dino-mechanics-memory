# Stage 1: the plateau was partly data, and the data was already on disk

**Date:** 2026-10-04 · **Run:** `runs/stage12_v3/arm_A.json` · **Manifest:** `rigid_multiboundary_v3`
**Sealed test:** untouched. Validation is byte-identical to v2, which is what makes the
comparison a comparison.

---

## The result

| | objects | steps | **validation** | fit |
|---|---|---|---|---|
| v2 control | 99 | 25,344 | **50.91°** | — |
| **arm A** | **259** | 24,822 | **40.36°** | 23.99° |

**−10.55° at matched compute, with no architecture change**, and ~3–4° below the
43–45° band that held across twenty-one experiments.

```
 step   val      step   val      step   val
 2000  50.02    10000  43.31    18000  41.67
 4000  46.77    12000  43.55    20000  41.01
 6000  45.38    14000  42.11    22000  40.17
 8000  43.89    16000  41.60    24000  40.68  -> 40.36 final
```

Monotone apart from LR-schedule plateaus, and converged at the end (40.17 / 40.68 /
40.36 is noise, not drift).

## Where the data came from: nowhere

No data was collected. v2's selection policy carried
`global_family_sampling: 1:1 rigid:soft-inclusive`, which capped rigid at 124 objects
so each could pair with one soft object — a requirement of the **deformation** study.
The rigid path trains with `families=("rigid",)` and discards the soft half before the
model sees it, so the pairing bought it nothing and cost it 160 objects.

| | |
|---|---|
| eligible, audited rigid objects | 322 |
| used by v2 | 124 (99 train / 13 val / 12 test) |
| **eligible and entirely unused** | **160** |

v3 adds those 160 to **train only**. Validation and test are copied byte-identical, so
the sealed test stays sealed and every historical number stays directly comparable.

## What this costs the rest of the project

**Every "closed" result was measured in this regime.** E15 (mixture), E16 (selection),
E28/E31 (physics selection), E30/E33 (heading readout) and T8 (heading objective) all
ran on 99 training objects, against a baseline ~10° worse than this one. The execution
plan flagged that caveat before this run; it now has teeth.

That does not mean they were wrong. It means they were answered at a different
operating point, and the ones whose conclusions depend on the size of the remaining
error — selection especially — should be re-tested against 40.36° before being treated
as settled.

**It also revises my own reasoning.** I split the 43–45° plateau as ~25° underfitting
and ~17° irreducible multimodality, and argued selection "does not bind until the 25°
is closed". About 10.5° of that 25° has now closed from data alone. The rest has not,
and whether it is reachable is open again.

## Caveats

- The control is a checkpoint from a slightly earlier harness revision. A v2 re-run
  under today's code would be a cleaner control and is now clearly worth the ~7 hours.
- Validation is 208 episodes from **13 objects**. Unchanged from v2 and therefore
  comparable, but a narrow base for a 10° claim.
- Matched **compute**, not matched passes: v3 sees each episode 6 times against v2's 16.
  Whether more passes over the larger pool helps further is untested.

## What this suggests next

1. **Re-run v2 under today's code** as a clean control (~7 h).
2. **Re-test the closed results** at the new operating point, starting with E15's
   mixture — if best-of-K still clears its null by a wide margin at 40.36°, the
   multimodality story survives the data correction; if it narrows, part of what
   looked like multimodality was underfitting.
3. **More passes** over the v3 pool, since this run was compute-matched rather than
   converged in passes.
