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

## Why it probably failed

The gradient did reach the trunk — that was gated before the run, finite with norm
11.2, and the gate itself was fixed after a first version used an objective that is
constant for any rotation and would have passed regardless.

The likeliest explanation is dilution. The term supervises **one frame of 59**, through
120 unrolled inner steps, against a loss dominated by the other 58. Arm B also fitted
its own training data *worse* (24.85 vs 23.99), which is what a weak, noisy extra
gradient looks like rather than a useful constraint.

A weight sweep is the obvious retry and is now cheap, the machinery existing. But a
term that costs 14% and moves 1pp at weight 1.0 is not promising at weight 5, and
raising it trades against the pose objective that produced the entire real gain.

## What this settles about the deterministic fix

The objection that prompted stage 2 was that seated descent is a post-hoc patch, and
looked like a jitter. Both halves now have answers:

- **the jitter was my implementation**, not the method — settling each resting frame
  independently let adjacent frames fall into different basins, up to 49° apart.
  Settling the segment once gives 0.08° inside the window, verified.
- **the structural alternative does not work.** Descent at inference takes 59% → 0%
  while *improving* rotation error; training through it does neither.

So the deterministic post-process stays, and the honest framing is that it is a
correct, measured refinement rather than a patch covering a modelling failure.

## What carried the gain

Stage 1 alone: **−10.55° and −10pp of impossible poses** (69% → 59% before any
correction), from 160 audited objects that were already on disk and excluded by a
manifest policy written for a different study.
