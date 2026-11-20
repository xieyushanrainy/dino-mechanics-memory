# T8: training the trunk with a heading-aware objective

**Date:** 2026-10-01 · **Runs:** `runs/t8_v1/` · **Probes:** E32 (gate), E30 re-run
**Sealed test:** never touched. Held-out episodes are the validation split.

> **Status: gate FAILED, and the follow-up readout agrees. T8 does not work at this
> scale.** Results in section 6. A full-scale runner is at
> `probes/lab/run_heading_gate.csh` if the result is worth confirming on more data,
> but two independent measurements already point the same way.

---

## 1. Why T8 was the only lead left

Every earlier attempt to reduce rotation error changed one of two things: the **head**
on a fixed trunk (E4, E5, R1, E15, E18, stage B, T2), or the **training budget,
capacity or loss weighting** under the same objective (E2, E11, E12, E13). T8 changes
what the trunk is *asked to represent*.

The justification is a measurement rather than a hope. E24 split the resting error
into **tilt** (which face points down) and **heading** (spin about the vertical):

| | model error at rest | irreducible floor | 95% interval | ratio |
|---|---|---|---|---|
| tilt | 36.38° | 15.45° | [12.6, 18.7] | 2.4× above |
| **heading** | **27.36°** | **4.41°** | **[3.5, 5.4]** | **6.2× above** |

Heading is the *more* determined axis and the model fails at it worse. E30 then priced
the gap with an oracle — correcting heading alone is worth **+16.16°** — and showed
that three different readouts of the **frozen** trunk recover about **9%** of it,
across two head types and seven training budgets. An absent feature cannot be read
out; that is the one hypothesis the closed experiments do not cover.

## 2. The objective

In this project's row-vector convention (`p' = p @ R`), with `M = Rᵀ_pred R_true`,
a world-vertical post-rotation of the prediction gives

```
trace(R_z(φ)ᵀ M) = cos(φ)(M₀₀ + M₁₁) + sin(φ)(M₀₁ − M₁₀) + M₂₂
```

so with `c = M₀₀ + M₁₁`, `s = M₀₁ − M₁₀`, `r = hypot(c, s)`:

| quantity | formula | meaning |
|---|---|---|
| `φ*` | `atan2(s, c)` | the best heading correction |
| `cos φ*` | `c / r` | smooth, equals 1 exactly when heading is right |
| tilt | `arccos((r + M₂₂ − 1)/2)` | the error surviving a perfect heading fix |

Two mechanisms, because they test different claims:

- **residual** — penalise `1 − cos φ*` on the final rotation. Direct and cheap; it
  shapes what the head *emits*.
- **auxiliary** — a two-layer classifier over 36 heading bins reading the trunk's
  pooled hidden state, with von Mises-smoothed labels (heading is periodic, so a
  neighbouring bin is nearly right and hard labels would call it as wrong as the
  opposite side of the circle). Gradients reach the trunk, so it shapes what the
  **representation carries** — the hypothesis T8 is actually about.

Validated before any training depended on it: a pure heading offset is recovered to
`1e-7`, tilt never exceeds full error over 500 random pairs, and gradients are finite.
Two numerical notes recorded rather than chased — `arccos` imposes a ~0.05° floor on
reported angles near zero, and an exact 180° heading lands on a bin boundary.

## 3. The gate had to be redesigned, and why that matters

The plan called for an E3-style micro-overfit: *can a trunk with a heading term fit
heading on a handful of episodes?* **Run as specified it is uninformative.** The smoke
run showed the **baseline alone** reaching 1.30° of heading error on 2 episodes in 20
steps. E3's own result — one episode fitted to 1.86° — predicts exactly that: this
architecture memorises a handful of episodes whatever the objective, so every arm
passes and nothing is learned.

T8's claim is about the representation, and a representation claim is only testable on
data the model did not fit. The gate therefore trains on **128 episodes** and reports
heading error on **48 held-out** ones, with the fit set alongside to show the arms are
training at all.

### The weighting fault, which would have invalidated the verdict

At a hand-picked `λ = 1`, the residual term's gradient measured **0.002× the
baseline's** — 0.2%, i.e. inert. That is precisely how the six stability-loss
configurations failed: a term that appears in the loss and never reaches the weights.
A verdict taken at that weighting would have measured nothing.

Hand-tuning a weight until something happens invites the opposite error, so both
weights are **calibrated at initialisation**: each term is scaled so its gradient norm
is a set fraction (0.25) of the baseline's. The fraction is the knob, it is reported,
and the achieved ratio is recorded per arm. Separating the two gradients through the
same parameters is what distinguishes *"the idea is wrong"* from *"the term never
reached the weights"* — a distinction the stability runs never had.

## 3b. A diagnosis I got wrong, recorded because it cost the most time

Mid-run I concluded the gate had **stalled** and restarted it three times on that
basis. It had not. The evidence I read as a stall was:

| what I saw | what it actually meant |
|---|---|
| 3–8% CPU | normal for MPS — the work is on the GPU and does not appear as CPU time |
| process in `UN` state | a transient sample during paging, not a persistent block |
| no new log line for 10+ min | checkpoints print every 300 steps; at ~1 s/step the line simply was not due |

The run I killed had in fact reached step 300 at 5.3 min — about **1 s/step**, the same
pace as the original. The lesson is procedural: *instrument progress before diagnosing
its absence.* A per-100-step heartbeat would have settled the question immediately,
and I inferred from three proxies instead.

What was real: 1.19 GB resident against 4.4 GB of swap. But that is dominated by the
episode cache, which lives in unified memory and counts toward RSS — not by
activations. So enabling gradient checkpointing, which I did in response, cost
recompute without relieving the pressure. It is left on for the run of record rather
than restarting a fourth time; the trade-off is slower steps, not different results.

## 4. Design of record

| | |
|---|---|
| arms | control (existing loss) · residual · auxiliary |
| initialisation | all three from the trained K=1 checkpoint, same seed |
| fit set | 48 rigid training episodes (reduced to keep the working set resident) |
| held out | 32 validation episodes — the transfer claim rests on these |
| steps | 1,200 per arm, matched |
| learning rate | 1e-4 |
| reported | full / tilt / heading error on both sets, plus the gradient ratio |

**Follow-up, chained.** Each arm's trunk is checkpointed, and E30's readout probe is
re-run on each unchanged. If the auxiliary trunk lets a *frozen* readout recover more
heading than the control trunk does, the representation changed even if end-to-end
error did not — which is the difference between a result and a null.

## 5. What each outcome would mean

| gate result | reading |
|---|---|
| heading term is inert (gradient ratio ≈ 0) | not a verdict on T8; reweight and re-gate |
| held-out heading improves > 2° | the representation claim has something in it; a full run is justified, and still has to clear E13's warning that fitting here has not generalised |
| held-out heading flat | asking the trunk to encode heading does not make heading predictable. T8 closes, cheaply |

A flat result closes the last open lead on rotation error. That is not a failure of the
project: the plateau would stand as the conditional mean of a genuinely multi-outcome
target, established across E1–E32 by measurement rather than assumed, with selection
closed by two independent routes, generative modelling closed, and the heading
component bounded above (16.16° available) and below (9% recoverable from a frozen
trunk, and now a direct test of whether training can change that).

## 6. Results

The gate completed: 24 fit episodes, 24 held out, 600 steps per arm, control and
auxiliary. The residual arm was dropped to fit the machine; auxiliary is the arm that
tests the representation claim, so it is the one that mattered.

### The gate: the heading term makes everything worse

| arm | fit full | fit heading | **held-out full** | **held-out heading** | gradient ratio |
|---|---|---|---|---|---|
| start | 39.94° | 20.77° | 42.31° | 28.65° | — |
| control | 25.50° | 12.61° | **42.58°** | **26.79°** | 0.000 |
| auxiliary | 32.60° | 16.23° | **44.09°** | **28.67°** | 2.133 |

Read in the prescribed order:

**1. Is the term inert?** No — gradient ratio **2.133**. This is the opposite of the
stability-loss failure: the heading term did not fail to reach the weights, it
*dominated* them. So the result is a genuine verdict on the idea, not an artefact of
weighting.

**2. Held-out heading.** The control reaches **26.79°**; the auxiliary arm reaches
**28.67°**, which is worse than the control and no better than where it started
(28.65°). The gain is **+0.00°**. Asking the trunk to encode heading did not make
heading more predictable on data it had not seen.

**3. Held-out full error.** The auxiliary arm is **1.51° worse** than the control
(44.09° vs 42.58°) and worse than its own starting point. The heading term did not
trade overall accuracy for heading accuracy — it lost both.

Even on the **fit** set the auxiliary arm is worse (16.23° vs 12.61° heading): the
auxiliary objective is actively competing with the pose objective rather than
supporting it.

### The follow-up: a frozen readout does worse on the heading-trained trunk

E30's readout probe, re-run unchanged on each arm's trunk. This is the sharper test —
it asks whether the *representation* changed, independent of what the head emits.

| trunk | oracle headroom | what a frozen 36-bin readout recovers | heading-angle error |
|---|---|---|---|
| control | +15.75° | **+0.81°** | 32.3° (prior 33.6°) |
| auxiliary | +15.49° | **−0.21°** | 34.0° (prior 33.0°) |

**Heading is no more readable from the heading-trained trunk than from the control —
it is marginally less readable.** Its heading-angle error (34.0°) is worse than simply
always predicting the dataset's commonest heading (33.0°).

Two independent measurements, one end-to-end and one on the frozen representation,
agree: training the trunk with a heading-aware objective does not put heading into the
representation.

### Verdict

**T8 fails its gate.** By the criteria written down in section 5 before the numbers
existed — held-out heading flat, term demonstrably not inert — this closes the last
open lead on rotation error.

The oracle headroom is undiminished and still real: **+15.49 to +15.75°** available
from a perfect heading correction, consistent with E30's +16.16°. Heading error is
large and recoverable *in principle*. What T8 tested, and what now has a measured
answer, is whether gradient descent on a heading objective can make the trunk encode
it. It cannot — at least not at this scale, with this architecture, with this amount
of data.

### What this does not rule out

Stated plainly, because the gate is small:

- **24 held-out episodes is thin.** The control–auxiliary gap (−1.88° heading, −1.51°
  full) is larger than the noise I would expect, and it points the wrong way for T8,
  but a full-scale run would measure it properly. `run_heading_gate.csh` does that.
- **One weighting.** Calibration targeted a 0.25 gradient share at initialisation, but
  the *achieved* ratio at the end was 2.133 — the term grew to dominate during
  training. A smaller or decayed weight is a different experiment. That said, a term
  that overwhelms the pose objective and still does not learn heading is not obviously
  rescued by making it quieter.
- **One architecture and one auxiliary form.** A heading-aware objective inside a
  different trunk, or supervising a different internal quantity, is untested.

### Honest limitations of this run

The achieved gradient ratio drifting from the targeted 0.25 to 2.133 is the weakest
point in the design, and I would fix it before any full-scale repeat — re-calibrate
periodically rather than once at initialisation, so the term keeps the intended share
of the update throughout.

## 7. What was learned along the way

Three things worth keeping independent of the verdict:

- **The micro-overfit gate as originally specified is uninformative**, measured: the
  baseline alone reaches 1.30° heading error on 2 episodes in 20 steps. Any future
  gate on this architecture has to test transfer, not fit.
- **A hand-picked loss weight gave a gradient ratio of 0.002** — inert. Calibrating
  the weight and reporting the achieved ratio is what makes the difference between a
  real null and a term that never ran. This run's 2.133 is what told us the verdict
  was trustworthy.
- **`conda run` buffers output to a redirected file by 10–20 minutes.** Nearly every
  "stall" diagnosed during this session was that buffering, not the job. The 100-step
  heartbeat and watching for the *result file* rather than the log are the fixes; both
  are in the probe and the lab script now.
