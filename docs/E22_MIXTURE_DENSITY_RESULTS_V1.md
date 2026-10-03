# E22: the mixture density readout — one prediction confirmed, two failed

**Date:** 2026-09-30
**Runs:** `runs/kubric_probes/e22_mixture_density_K{5,8}.json`
**Data:** all 208 rigid validation episodes, our dataset. No training.
**Sealed test:** not used.

---

## Result

| | K=5 | K=8 |
|---|---|---|
| best-of-K (oracle) | 32.32° | **30.48°** |
| single head (baseline) | 41.74° | 41.74° |
| chordal mean | 44.62° | 46.32° |
| **top-weighted mode** | **50.04°** | **49.13°** |
| unstable rest — top mode | **63.9%** | **65.9%** |
| unstable rest — chordal mean | 66.9% | 68.1% |
| merged modes | 3.26 of 5 | 5.38 of 8 |
| top mode weight | 51.4% | 35.5% |
| **Voronoi-WTA NLL** | **0.669** | 0.892 |

The probe reproduces Stage 2's numbers on quantities they share — best-of-K 32.32
against 32.22, single head 41.74 against 42.32, chordal mean 44.62 against 45.80 —
so it is measuring the same things.

## Against the registered predictions

**"Top-mode angular error ≈ the baseline, not better." — WRONG.** It is 8° worse
than both the chordal mean and the single head. Obvious in hindsight: the mean
minimises average error by construction, and committing to a mode held at 51%
confidence means being badly wrong about half the time. E16 and E17 said as much;
I should have expected a loss rather than parity.

**"Top-mode unstable rest much lower than the mean's." — DIRECTIONALLY RIGHT,
MAGNITUDE WRONG.** 3.0pp at K=5 and 2.2pp at K=8, against the 5pp threshold set in
advance. Both remain 64–68% unstable. **Committing to a real hypothesis is not
what makes a pose supportable.** The deterministic projection is still the only
thing that does.

**"Merged modes noticeably fewer than K." — CORRECT.** 5 → 3.26 and 8 → 5.38.

So the two things I claimed stage 2 would deliver — an actionable single pose, and
plausible resting poses — did not materialise.

## What it did deliver, and it reverses a Stage 2 conclusion

**best-of-K and NLL disagree about K.**

| | best-of-K prefers | NLL prefers |
|---|---|---|
| K=5 | 32.32 | **0.669** |
| K=8 | **30.48** | 0.892 |

More hypotheses look better under best-of-K and **worse** as a density. K=8 merges
to 5.38 modes with its top mode at only 35.5% — over-segmentation, exactly the
pathology the 2026 GMM paper describes.

This matters because best-of-K was the number we had been treating as the
headline, and it **systematically rewards adding hypotheses**: min-over-K can only
fall as K grows. NLL cannot be gamed that way. On the honest metric **K=5 beats
K=8**, which reverses the reading of Stage 2's dose-response.

It also independently motivates aWTA, whose stated benefit is reducing the number
of hypotheses required.

## Corrections to earlier documents

`ROTATION_MULTIMODALITY_RESULTS_V1.md` presents the dose-response — best-of-K
falling monotonically from 42.32 to 30.34 as K grows — as evidence for
multimodality. That reading stands: the margin over the matched-spread jitter null
also grows with K, which random hedging cannot produce.

But the implication that **larger K is better** does not stand. Under a density
score, K=8 is worse than K=5. The dose-response is evidence about the target's
multimodality; it is not a recommendation for K.

`DISTRIBUTIONAL_ARCHITECTURE_SURVEY_V1.md` claims stage 2 would make the output
"actionable" via a top-weighted mode. On this evidence it does not. What stage 2
actually provides is a **score** (NLL), which is a narrower but real benefit: it
is the first honest single number this project has had for the mixture, where
best-of-K is oracle-inflated and the committed pose is mean-deflated.

## What stands

* The mixture is a density estimator, and the Voronoi readout scores it. ✓
* K=5 is the right size on the honest metric, not K=8. ✓ *(new)*
* Mode merging works mechanically: over-segmentation is real and measurable. ✓
* Neither point prediction nor resting-pose plausibility is solved by mode
  selection. ✗ *(the projection remains necessary)*
