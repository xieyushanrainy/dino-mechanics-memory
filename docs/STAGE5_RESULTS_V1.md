# Stage 5 — the generative head: a negative result with a mechanism

**Date:** 2026-09-16
**Runs:** `runs/stage5/` (two frozen arms from the lab, one unfrozen arm local),
plus probes E19 and E20
**Sealed test used:** no

---

## Summary

A flow-matching head over the pose sequence produces **genuine distributional
structure** but fails both goals it was built for: it does not beat a twenty-line
winner-take-all mixture on sample quality, and its uncertainty is uncalibrated.

The interesting part is *why* the calibration failed. E20 shows the information
was there all along — a supervised head extracts it at Spearman **+0.436** from
the same frozen features where the flow's own spread scored **+0.057**. The
failure was the objective, not the data.

---

## 1. The arms

| arm | trunk | spread | min-of-8 | jitter null | margin | committed |
|---|---|---|---|---|---|---|
| flow w128 | frozen | 41.0 | 33.05 | 53.12 | **+20.08** | 43.03 |
| flow w256 | frozen | 39.9 | 33.03 | 52.60 | **+19.57** | 42.86 |
| flow w256 | unfrozen | 58.7 | 38.58 | 61.66 | +23.08 | 51.78 |
| *mixture K=5* | — | 42.2 | **32.22** | 53.65 | **+21.43** | 45.80 |
| *mixture K=8* | — | 51.4 | **30.34** | 58.06 | **+27.72** | 47.49 |

Anchor (point model) 42.32°. E8 irreducible floor 18.60°.

**What worked.** Every arm clears its matched-spread jitter null by ~20°, so
these are real distributions, not hedges. The frozen arms leave the point
estimate untouched (42.86 against the anchor's 42.32).

**What did not.** The discrete mixture beats the flow on both the error and the
null margin. Capacity does not bind: 1.26M and 4.99M parameters agree to two
decimals.

**The unfrozen arm is not evidence.** It OOMed first (gradient checkpointing was
hardcoded off, ~1 GB per graph block once the trunk is trainable), and on the
rerun it used one learning rate — 3e-4 — for both a fresh head and a converged
trunk. Its committed pose climbs to 70.6° by step 7392 before partially
recovering: the trunk was being damaged. It reached the lowest training loss of
any arm (0.056) and the worst held-out numbers. Read it as "unfreezing at this
learning rate hurts", nothing more. E20 closes the question it was meant to
answer, so the rerun was dropped.

## 2. Calibration failed (E19)

Predicted spread against true per-episode uncertainty, 464 episodes, siblings
within 1.0 standardised observation distance:

| episodes sorted by true uncertainty | true | model said |
|---|---|---|
| most predictable quarter | 12.3° | 24.3° |
| second quarter | 23.7° | 24.4° |
| third quarter | 38.4° | 24.7° |
| most chaotic quarter | **77.4°** | **25.8°** |

True uncertainty varies six-fold; the model's answer moves by 1.5°. Spearman
**+0.057** — indistinguishable from none.

Pearson (+0.126) sits at twice Spearman, the signature of a heavy tail: a few
violent bounces create the appearance of a relationship that vanishes under
ranking. Spearman is the honest statistic here and is what is quoted.

## 3. The information was there (E20)

A 13k-parameter head on the **same frozen features**, trained to regress episode
uncertainty directly, held out **by object** so no sibling pair straddles the
split:

| | Spearman | vs predict-the-mean |
|---|---|---|
| flow's own spread (E19) | +0.057 | — |
| supervised head (E20) | **+0.436** | −2.20° MAE |

Asked directly, the signal is there. Left for a generative objective to discover
as a side effect, it is not.

**The mechanism.** Each episode appears once with one outcome, so matching the
*marginal* distribution — one width, ~25°, about the dataset average — minimises
a plain flow-matching loss perfectly well. Conditional spread is never rewarded,
so it is never learned.

Stated generally, and this is the claim worth citing:

> A generative objective does not automatically yield calibrated **conditional**
> uncertainty when each conditioning is observed exactly once.

**Replication.** Three seeds, each holding out a different set of objects:

| seed | held-out episodes | Spearman | MAE vs predict-the-mean |
|---|---|---|---|
| 42 | 121 | +0.436 | −2.20° |
| 123 | 120 | +0.514 | −3.29° |
| 456 | 124 | +0.337 | −0.93° |
| **mean** | | **+0.429** | −2.14° |

Every seed lands well clear of zero and of the flow's +0.057. The range
(0.34–0.51) is real variation, but the finding does not depend on which objects
it is tested on.

**Limits.** The MAE gain is the weak half and swings 0.93–3.29°: the head *ranks*
situations by risk reliably while estimating the *magnitude* of uncertainty
poorly. Read it as a triage signal ("do not trust this drop"), not as a
calibrated uncertainty estimate. ~120 held-out episodes per seed, and only 464 of
1792 episodes carry a label at all, since a label requires a near sibling.

## 4. Consequences

**R2b is withdrawn.** `ARCHITECTURE_REVAMP_V1.md` §3 recommended a generative
head on the strength of Stages 2 and 3. Stage 5 ran it and it does not beat the
mixture. The recommendation does not survive its own test.

**What to use instead.** The discrete mixture (K=8, min-of-8 30.34, null margin
+27.72) for samples; the deterministic non-penetration and stable-pose
projection for physically valid resting poses; the E20 head for a confidence
signal.

**The open direction, if time allowed.** Supervise the spread explicitly — train
the flow with an auxiliary term on predicted versus sibling-measured spread, or
batch siblings together so several outcomes share a conditioning. E20 shows the
target exists; the question is whether a generative model can be made to use it.
Untested.

---

## The three negatives, together

Three attempts to *learn* a solution have now failed at three different points,
each with a measured mechanism:

| attempt | ceiling | mechanism |
|---|---|---|
| learn static stability as a loss term | 0.8–1.8° across six configs | optimisation barrier — escaping a balanced pose needs a large rotation through poses that score worse |
| learn which mode occurs | 0.96× chance | mode choice is independent of the observation, so no function of it can predict the mode |
| learn calibrated uncertainty generatively | +0.057 vs +0.436 supervised | a marginal fit minimises the loss; conditional spread is never rewarded |

Each has a deterministic or supervised counterpart that does work. That pattern
is the result, and it is more informative than a benchmark improvement would
have been.
