# Stage 2: training through the settling does not teach the model to settle

**Date:** 2026-10-04 · **Runs:** `runs/stage12_v3/arm_{A,B}.json`, `e29_arm{A,B}.json`
**Sealed test:** untouched throughout.

---

## The design

Two arms off the **same** v3 pool, same seed, same budget, so any difference is
attributable to the loss and nothing else:

| arm | data | objective |
|---|---|---|
| A | 259 objects, 4,137 episodes | the existing loss |
| B | the same | **+ differentiable seated settling** on the resting pose |

The claim under test: pass the predicted pose through a differentiable settling
operator and compare the **settled** pose to truth, so the model learns to emit poses
that are already at an energy minimum — making plausibility structural rather than a
post-process.

## Result: a null, with a cost

### Rotation error — no effect

| | validation | fit |
|---|---|---|
| v2 control (99 objects) | 50.91° | — |
| **arm A** | **40.36°** | 23.99° |
| arm B | 40.81° | 24.85° |

Twelve matched checkpoints, arm B never more than 0.70° from arm A and oscillating in
sign (−0.39 … +0.70). Noise, not an effect.

### The measurement stage 2 was actually built for — also no effect

Does the model **emit** settled poses, with no inference-time correction? e29's raw
prediction row, 104 validation episodes, resting window:

| | arm A | arm B |
|---|---|---|
| **unstable fraction** | **59%** | **58%** |
| support margin | +0.111 | +0.100 |
| resting rotation error | 50.00° | 50.93° |

**One percentage point.** And both arms still need exactly the same inference-time fix:

| | arm A | arm B |
|---|---|---|
| + seated descent | 2% | 3% |
| + descent & noise-kick | **0%** | **0%** |

Cost of the term: **+0.45° validation, +14% step time, −1pp of impossible poses.**

> **Correction, 2026-10-04.** Earlier versions of this file said descent fixes poses
> *while improving* rotation error. That is withdrawn. The improvement was an artifact
> of including the 20/104 episodes whose object never comes to rest — where the
> method's premise does not hold, the model is 77.5° wrong, and any stable pose is
> closer to truth (−3.30°). On the 84 episodes that genuinely rest, descent **costs
> +0.22°**. See `STAGE3_PROBE_RESULTS_V1.md` §6.

## RETRACTED, 2026-10-05 — the consensus explanation was wrong

> Everything in the section below about "no cross-episode gradient consensus" is
> **withdrawn**. E48 measured gradient *survival* — `‖mean gradient‖ / mean‖gradient‖`,
> which is what actually decides whether a minibatch cancels — over 23 episodes:
>
> | signal | survival | vs random | |
> |---|---|---|---|
> | **main loss** | 0.206 | **0.99×** | and it trains fine |
> | settled loss | 0.222 | 1.07× | *better* than the main loss |
>
> The main loss's per-episode gradients cancel at about the random-direction rate
> and it trains anyway: near-orthogonal per-example gradients are the normal
> condition in deep learning, not a pathology. So "49% of pairs positive is a coin
> flip, therefore untrainable" had no discriminating power — the main loss scores
> no better.
>
> The pairwise cosine I built the argument on is also too noisy to read at this
> sample size: the main loss measured **+0.060** in E36 and **−0.052** in E48 on the
> same checkpoint, so its sign is not stable.
>
> **Second retraction, same day — E49.** The survival figures in the table above
> should not be quoted either. Raw survival is not scale-invariant: it rises when a
> single episode's gradient dominates, and the main loss's own figure moved from
> 0.99× to **1.73×** between two subsets of this one validation pool. The measure
> without that defect normalises each episode to unit length first, and the settled
> term **was never re-measured that way**. See `E49_SURVIVAL_SKEW_V1.md`.
>
> Two consequences, and they survive both retractions. The stage-2 null **still has
> no established mechanism** — now because every measurement of it has been
> withdrawn, not because one came out null. And **a weight sweep is back on the
> table** — I ruled it out on this reasoning, and that reasoning does not hold.

## Why it failed — superseded, see the retraction above

The gradient did reach the trunk — that was gated before the run, finite with norm
11.2, and the gate itself was fixed after a first version used an objective that is
constant for any rotation and would have passed regardless.

Dilution was my first guess and it is **wrong**. Four candidate mechanisms were
measured (`e34`, `e35`, `e36`; results in `runs/stage12_v3/`), and the first three are
refuted outright:

| mechanism | prediction | measured | |
|---|---|---|---|
| dilution / weight too small | gradient share ≈ 0 | **0.11–0.13** of baseline | refuted |
| settle map locally flat | Jacobian norm ≈ 0 | **3.0–3.5** (identity = 3.00) | refuted |
| redundant with pose loss | cosine ≈ +1 | **+0.08 (A), +0.22 (B)** | refuted |
| direction conflict | cosine stably negative | mean ≈ 0, **sign flips** | not this either |

The term reaches the weights (it touches 98.4% of parameter coordinates), the map it
differentiates through is well-conditioned, and it is not restating the pose objective.

What the numbers do show is in the **spread**, not the mean. Per-episode the settled
gradient is live; across episodes it has **no shared direction**:

| | main loss | settled term |
|---|---|---|
| pairwise cosine, arm B | **+0.215**, 67% of pairs positive | **−0.015**, 49% positive |
| pairwise cosine, arm A | +0.060, 53% positive | −0.022, 46% positive |

49% is a coin flip. Which way to correct a pose depends on **which basin that object
currently sits in and on its own shape** — one object needs more tilt, the next needs
less — so no single update to shared weights lowers the term for all of them. Summed
over a minibatch the contributions cancel, leaving variance without systematic signal.
That is also the real reason arm B fitted its *own training data* worse (24.85 vs
23.99): a high-variance, zero-mean gradient, which I had misread as dilution.

This is the same selection problem E16/E17/E28/E31 closed twice, arriving in gradient
form. A weight sweep does not address it — scaling a direction whose cross-episode
mean is zero scales the variance, not the signal.

**The useful consequence.** Per-episode well-conditioned + no cross-episode consensus
is precisely the case where an inference-time operation should beat a training-time
loss. Seated descent is applied per episode, where the signal is informative (Jacobian
3.4, moves the pose 10–14°, takes 61% → 0% impossible poses). So the
post-process is not a patch for want of a better idea: the constraint it enforces has
been measured to have no consistent gradient direction across objects, and therefore
cannot be absorbed into shared weights by this route.

Caveats: 13 episodes, 78 pairs, one seed; pairs are not independent, so these are read
as directions, not p-values. Arm A's own main-loss agreement is weak (+0.060), so the
arm B contrast (+0.215 vs −0.015) is the cleaner of the two.

## What this settles about the deterministic fix

The objection that prompted stage 2 was that seated descent is a post-hoc patch, and
looked like a jitter. Both halves now have answers:

- **the jitter was my implementation**, not the method — settling each resting frame
  independently let adjacent frames fall into different basins, up to 49° apart.
  Settling the segment once gives 0.08° inside the window, verified.
- **this particular structural alternative did not work** — narrower than the
  original wording here claimed. What was tested is one formulation, at one weight
  (1.0), supervising one frame (the last resting frame), at one seed. Descent at
  inference takes 61% → 0% impossible poses, at a cost of +0.22° (descent) to
  +1.07° (descent plus noise-kick); this version of training through it achieves
  neither the plausibility nor the error. "Putting settling in the model cannot work" is **not**
  established: stage 3 (rest onset + a single resting pose, the only genuine
  trunk-structure change in the plan) was never built or run.

So the deterministic post-process stays, and the honest framing is that it is a
correct, measured refinement rather than a patch covering a modelling failure.

## What carried the gain

Stage 1 alone: **−10.55° and −10pp of impossible poses** (69% → 59% before any
correction), from 160 audited objects that were already on disk and excluded by a
manifest policy written for a different study.
