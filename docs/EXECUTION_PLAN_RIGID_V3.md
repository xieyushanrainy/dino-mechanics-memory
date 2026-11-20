# Execution plan: data, settled mixture, resting structure

**Date:** 2026-10-03 · **Branch:** `kubricrigid` · **Scope:** stages 1–3 below
**Sealed test:** unchanged by every stage here. See §1.2.

---

## 0. Why this order

Splitting the 43–45° plateau by what each part is caused by:

| | size | cause | addressed by |
|---|---|---|---|
| 43–45° → ~19° | **~25°** | underfitting / too few objects | **stage 1** |
| ~19° → floor | ~17° | genuine multimodality (E8: 16.9–18.6°) | stage 2, partially |
| jitter in the resting window | — | 59 quasi-independent poses | **stage 3** |

The ~25° is the big number and it is **not** mean collapse. Evidence: E10 (train 47.9 ≈
validation 44.6 — both unfitted), E12 (fit reaches **0.11°** given enough passes, so the
model *can* fit), E13 (112k steps: fit **−11.14°**, validation **+0.47°** — it overfits
the moment you push it). That is a data-limited signature on **99 rigid training
objects**.

**Selection only governs the last ~17°.** It is closed twice (E16 learned at 0.96×
chance; E28/E31 physics beats chance but loses to averaging) — but it does not bind
until stage 1 has closed the 25°.

### A caveat that applies to every "closed" result

E15, E16, E28, E30, E33, T8 were all measured on 99 rigid training objects. After stage
1 some may need re-testing. This plan does not assume they still hold.

---

## 1. Stage 1 — more objects, same architecture

**Change:** none to the model. Only the manifest and the training pool.

### 1.1 What is available

`global_family_sampling: 1:1 rigid:soft-inclusive` capped rigid at 124 objects purely
to pair with 124 soft ones, for the deformation study. The rigid path does not need
that pairing.

| | objects |
|---|---|
| eligible realistic rigid (audit catalog) | 322 |
| currently in the manifest | 124 (99 train / 13 val / 12 test) |
| **eligible and entirely unused** | **160** |

### 1.2 The rebuild is add-only, which protects everything

**Validation and test are copied across unchanged.** The 160 new objects go to **train
only**. Consequences, and they are the reason for doing it this way:

- the **sealed test is byte-identical** — 12 rigid objects, same uids
- **every historical validation number stays comparable** — same 13 objects, so the
  new trunk can be compared directly against 44.6°, 50.91°, and the E15 curve
- no object appears in two splits, because the 160 are disjoint from all splits by
  construction

Rigid training objects **99 → 259** (2.6×); episodes roughly **1584 → 4100**.

### 1.3 Run

1. Build `data/manifests/rigid_multiboundary_v3.json` by the rule above.
2. Verify: test uids identical to v2, validation uids identical to v2, no uid in two
   splits, every new uid resolves to a readable sample.
3. Retrain the two-pass trunk, same config, same seed, on the v3 train pool.
4. Evaluate on the **unchanged** validation split.

### 1.4 Acceptance

| outcome | reading |
|---|---|
| validation < 40° | the data story is right and the plateau was partly starvation |
| 40–45° | partial; re-run the E12 passes curve to see whether it is now passes-limited |
| no change | data is not the constraint, and the 25° needs another explanation |

Budget: a few hours of training. **Nothing else starts until this number exists**,
because it is the baseline the other two stages are judged against.

---

## 2. Stage 2 — K heads, each settled

**Change:** the output head and the loss. The trunk is untouched.

### 2.1 What it is

```
trunk  →  K pose heads                                   (E15, validated)
each head's pose  →  differentiable seated settling       (E27, validated)
winner-take-all loss on the SETTLED poses                 (new)
```

### 2.2 Why this combination and not something else

- **E15**: K heads cover the outcome distribution — best-of-8 **30.34°** against a
  single head's 42.32°, clearing a matched-spread null by **+27.72**. Reproduced on
  Kubric (K6: **41.57°**, margin **+15.01**, growing with K).
- **Stage B**: the true resting pose lies within a median **5.0°** of an enumerated
  stable face, 94% within 15°. The answer space really is discrete.
- **E27**: the settling energy's minima **are** those stable faces.

So settling each head pushes the K heads onto **different stable faces** — which is
exactly the shape stage B measured the answer space to have. That is the argument; it
is not "add two good things together".

### 2.3 Why it is not the six failed stability-loss runs

Those penalised a stability **scalar** and learned 0.8–1.8° with ~58° available,
because escaping a balanced pose needs a large rotation through intermediate poses
that all score worse. Differentiating **through** the settling is different: the inner
loop crosses that barrier, and the outer gradient only needs to know which way to nudge
the raw output so the settled result improves.

### 2.4 Build note

`settle()` currently returns under `no_grad` and is **not** differentiable. It needs an
unrolled version that keeps the graph — 3 parameters × ~15 steps, cheap per sample but
real across batch × frames × K. Gate it on a micro-check first: does gradient actually
flow from the settled pose back to the trunk, with a finite non-trivial norm?

### 2.5 What this does and does not promise

**Does:** every head is a physically holdable pose; the output becomes an honest set of
possible outcomes.

**Does not:** improve the committed single-pose error. Worse — it **removes averaging
as an escape hatch**, because the mean of two valid stable poses is not a valid stable
pose. E17 measured chordal mean at 47.96° against a 45.67° single head; once heads sit
on distinct faces, averaging becomes clearly wrong and selection becomes mandatory.

Charter this as **physical validity and calibrated multimodality**, not accuracy.

### 2.6 Acceptance

| | |
|---|---|
| gradient reaches the trunk, norm not negligible | otherwise the term is inert — the stability-loss failure mode |
| best-of-K improves over stage 1's single head | the heads are covering outcomes |
| each head's unstable fraction ≈ 0 **without inference-time settling** | the model learned to emit settled poses, which is the whole point |
| heads land on **distinct** stable faces | measure pairwise tilt distance; if they collapse to one face, WTA did not run |

---

## 3. Stage 3 — a resting object has one pose

**Change:** the trunk's temporal output structure. This is the only genuine
architecture change in this plan.

### 3.1 The defect, measured today

The model predicts 59 quasi-independent poses. Physically, once an object is at rest
its pose is **constant**. Measured frame-to-frame rotation change in the resting
window:

| | mean | max |
|---|---|---|
| raw prediction | 0.23–1.66° | 0.30–9.34° |
| after per-frame settling | 0.80–5.29° | **49.24°** |

Even the raw model is wrong — a settled object should read **0.00°**. Per-frame
settling then made it far worse, because adjacent frames fall into different basins.
The settle-once fix brings it to **0.08°**, but by patching, not by structure.

### 3.2 The change

Predict a **rest onset** plus a **single resting pose**; every frame after onset shares
it. Jitter becomes **zero by construction** — no ramp, no post-process.

### 3.3 Why this is not stage C, which failed

Stage C interpolated the **whole trajectory** toward the endpoint and cost 2.57°,
because it distorted the bounce phase. This constrains **only post-onset frames** and
leaves the bounce untouched.

### 3.4 Acceptance

| | |
|---|---|
| resting-window jitter = 0 by construction | structural, not measured-and-hoped |
| bounce-phase error unchanged vs stage 1 | confirms it is not stage C in disguise |
| rest onset accuracy | if onset is badly predicted the constraint fires at the wrong time |

---

## 4. Dependencies

```
stage 1  ──┬──>  stage 2   (needs the new baseline to judge against)
           └──>  stage 3   (independent of 2; can run in parallel)
```

Stage 2 and 3 are independent of each other and both depend on stage 1 only for a
baseline. Stage 1 must finish first regardless.

## 5. What would make me stop

- Stage 1 shows no improvement → the 25° is not data, and stages 2–3 are cosmetic
  relative to it. Re-open the question of what the 25° is.
- Stage 2's gradient is inert → reweight once, then stop; it is the stability-loss
  failure again.
- Stage 3 degrades the bounce → it has become stage C; revert.
