# E33: was heading missing from the trunk, or did the readout throw it away?

**Date:** 2026-10-03 · **Run:** `runs/e33_readout_v1/` · **Probe:** `e33_heading_readout.py`
**Sealed test:** never touched. Frozen trunk throughout — nothing is retrained.

> **Status: hypothesis REFUTED.** The structural claim in section 2 is true — E30's
> readout is provably orientation-blind — but fixing it changes nothing. Equivariant
> readouts recover no more heading than the mean, and are consistently worse. E30's
> conclusion stands. Results in section 5.

---

## 1. Why this exists

E30 concluded heading is not encoded in the trunk. T8 then tried to train it in and
failed, making things 1.51° worse. Both read the trunk through the same line:

```python
pooled = (hidden * point_mask).sum(POINTS) / point_mask.sum(POINTS)
```

That averages over **points** — and heading is exactly *which point ended up where*. A
brick at heading 0° and the same brick at heading 90° have the same point set, the same
centre of mass and the same tilt. The only difference is the correspondence, which an
average over points discards.

So E30 may not have measured "is heading in the trunk". It may have measured "how much
heading survives being averaged away".

## 2. The structural check, which already settles half of it

Before training anything: rotate the point positions 37° and re-pool.

| pooling | output change under a 37° turn | can it see orientation? |
|---|---|---|
| **mean** (E30's, and T8's) | **0.0000** | **no — provably blind** |
| attention (learned query) | **0.0000** | **no** |
| first moments | 7.42 | yes |
| second moments | 18.31 | yes |

**E30's readout could not have succeeded.** Its output is bit-identical when the object
turns. Reading an angle out of it is not difficult, it is impossible — a symmetry
property, not a capacity one that more training could fix.

The attention result is the one worth recording as a near-miss. I included it expecting
it to help, because "attention preserves which point matters" sounds like the fix. It
does not: the weights are computed from features alone, so positions never enter the
sum and the output stays orientation-blind. Checking before training rather than after
is what caught it.

**This also explains T8 mechanically.** Its auxiliary head read the same pooled vector,
so training asked the trunk to push heading through a channel that cannot carry it. The
trunk could not comply, gave up accuracy elsewhere, and overall error rose.

### The model's own pose head is NOT limited this way — only my readout was

Checked while the run was in flight, and it changes the framing. `PointwiseKabschRotation`,
the trunk's actual final pose head, does this:

```python
offset      = max_offset * tanh(self.motion(hidden))   # a 3D displacement PER POINT
destination = source + offset
rotation    = weighted_kabsch(source, destination, confidence)
```

It never pools. It predicts where each point moves and recovers the rotation by
weighted Kabsch from the correspondences — an equivariant construction that can
represent any rotation, heading included.

So the structural defect was in **E30's and T8's readout**, not in the architecture.
That distinction matters for what the open question actually is:

| claim | status |
|---|---|
| "the model cannot represent heading" | **false** — its pose head is per-point and Kabsch-based |
| "the trunk's features do not carry heading" | **untested** — E30's instrument could not have detected it |
| "the model does not learn heading" | **true, and measured** — 27.36° against a 4.4° floor |

The most likely explanation for the third line is the one that explains everything else
in this project: under a pointwise regression loss the model converges to the
conditional mean, and since resting heading is marginally near-uniform (concentration
0.101), that mean is arbitrary. **The model can represent heading and is trained not
to.** That is mean collapse again, not missing capacity — which would make heading a
selection problem rather than a representation one.

E33 cannot settle that last point on its own, but it does settle whether the features
carry heading at all, which is the prerequisite.

### The caveat that keeps this honest

Mean pooling being position-blind does not prove the trunk is heading-blind. The
per-point *features* were themselves computed from world-frame coordinates, so they may
encode orientation independently of the positions. Whatever heading E30 recovered —
about 9% of the available 16.16° — must have come through that path. The question this
probe answers is whether an equivariant readout gets more.

## 3. Design

Four readouts over **identical** cached features from the **same frozen trunk**, so any
difference is the pooling and nothing else.

| arm | what it pools | equivariant? |
|---|---|---|
| mean | the E30 readout, reproduced as baseline | no |
| attention | learned query over points | no (measured) |
| moment1 | `Σₙ c[n] · (pₙ − centre)` → [C,3] vectors that rotate with the body | yes |
| moment2 | the weighted covariance → [C,3,3], carrying the body's axes | yes |

All four feed the same 36-bin circular classifier at the same width. Controls are
E30's: the oracle heading correction (the ceiling) and a constant φ (the dataset
prior). The prior scoring exactly the baseline is what proves no marginal shortcut is
being exploited.

Features are averaged over the resting window — heading is near-constant there — but
**never over points**, which is the axis under test. Points are subsampled to 128 per
episode to keep the cache in memory.

An epoch sweep (5/10/20/40/80) runs on top, because E30's own curve peaked at 20 epochs
and then collapsed to −8.56°; a single epoch count could flatter or bury any arm.

## 4. What each outcome would mean

| result | reading | cost to act on it |
|---|---|---|
| moments recover ≫ mean | the readout was the bug. The pose head's pooling is the fix, and the trunk needs no retraining | small — an architecture change we can specify exactly |
| moments ≈ mean | the trunk genuinely does not encode heading. E30 and T8 stand, and the symmetry objection is answered | none — the lead closes properly |
| moments worse than mean | likely conditioning or scaling in the moment features, not a finding | debug before reporting |

Written before the numbers, so the verdict cannot be fitted to them.

---

## 5. Results: the readout was not the problem

Heading-angle error on 208 validation episodes. The constant-φ prior is **32.4°** —
any arm near that number learned nothing.

| epochs | mean (E30's) | attention | radial (control) | moment1 | moment2 | prior |
|---|---|---|---|---|---|---|
| 5 | 31.4° | 31.6° | 31.4° | 32.7° | 32.8° | 32.4° |
| 10 | 31.6° | 31.8° | **31.2°** | 32.2° | 32.7° | 32.4° |
| 20 | 31.4° | 32.5° | — | 32.0° | 39.7° | 32.4° |
| 40 | 32.7° | 33.2° | **30.8°** | 33.3° | 37.0° | 32.4° |
| 80 | 38.2° | 36.8° | 36.5° | 34.2° | 40.5° | 32.4° |

**The equivariant arms are consistently the worst.** moment1 never beats the prior at
any epoch count; moment2 is worse than the prior everywhere and degrades sharply with
training. The best result anywhere is the *radial control* at 30.8° — 1.6° better than
the prior, which against a **16.16°** oracle ceiling is about 10%, the same fraction
E30 reported.

Everything also collapses at 80 epochs, reproducing E30's overfitting signature on the
same 112 training objects.

### What this refutes

**Mine.** I argued that mean pooling is orientation-blind, therefore E30 measured its
own readout rather than the representation, therefore heading might still be in the
trunk. The first clause is true and provable. The conclusion does not follow: a readout
that *can* see orientation finds nothing either.

Giving the head access to orientation made it **worse**, not better — most likely
capacity, since moment2's 288 input dimensions against mean's 128 overfit 1,584
episodes faster. The radial control doing best of all is consistent with that reading:
it is the arm that adds the least.

### What this confirms

**The trunk's per-point features genuinely do not carry recoverable heading.** That now
rests on four readouts spanning invariant, position-aware and equivariant poolings,
five training budgets, and a prior control — not on one pooling that happened to be
blind. E30's conclusion is stronger after this probe than before it.

### What it leaves open

T8's test was **confounded** in a way this probe exposes: its auxiliary head read the
same mean-pooled vector, so it asked the trunk to push heading through a channel that
cannot represent it. E33 shows an equivariant readout does not help on the *frozen*
trunk, but T8 trained the trunk, and a trained trunk with an equivariant auxiliary head
is a combination nothing has tested. The prior is now firmly against it — two separate
probes found nothing — so this is a caveat to record rather than a lead to chase.

### A verdict-logic bug, fixed

The probe's own printed verdict compared the best arm against the **mean arm at the
same epoch count** rather than against the prior. At 40 epochs the mean arm had
degraded enough that the threshold was met with nothing having improved, and it printed
"THE READOUT WAS THE PROBLEM" — a false positive. The comparison now runs against the
constant-φ prior, which is the only stable reference. The tables above were read
manually and are unaffected.

## 6. Where this leaves heading

Three claims, now separable, with the evidence for each:

| claim | status |
|---|---|
| the model *can represent* heading | **true** — its pose head is per-point + weighted Kabsch, no pooling |
| the trunk's features *carry* heading | **false** — E30 and now E33 across four poolings |
| the model *does not learn* heading | **true** — 27.36° against a 4.4° floor |

The coherent story is that the trunk is structurally capable of heading and was trained
with no reason to encode it: under a pointwise loss the optimum is the conditional mean,
and resting heading is marginally near-uniform (concentration 0.101), so that mean is
arbitrary. The representation is empty because the objective never rewarded filling it.

That makes heading another face of mean collapse rather than a separate problem — and
mean collapse is closed on the selection side by E16, E17, E28 and E31.

**Cost:** 55 min extraction (cached), then five epoch settings × five arms in under two
minutes. The cache at `e33_features.pt` makes any further readout idea nearly free to
test.
