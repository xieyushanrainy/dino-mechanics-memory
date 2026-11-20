# Kubric design probes: generative or not, graph or not, and what DINO carries

**Date:** 2026-09-30
**Data:** all 1,000 scenes / 6,499 object trajectories / 929 assets
**Method:** ground truth only, no model trained. Ridge regression held out **by
asset**, since each asset appears in ~7 scenes and a scene-wise split would leak.
**Scripts:** `experiments/kubric_multiobject_v1/k1_dataset_probes.py` plus three
follow-ups.

---

## Q1 — Is a generative model warranted? **Yes, more strongly than on our data.**

The E8 measurement repeated on Kubric: pair instances of the same asset, bin by how
close their observed launch conditions are, and measure outcome divergence.

| observation gap | pairs | outcome divergence |
|---|---|---|
| 0.00–0.25 | **0** | — |
| 0.25–0.50 | 8 | 115.4° |
| 0.50–1.00 | 386 | 126.0° |
| 1.00–2.00 | 4,154 | 127.8° |
| 2.00–4.00 | 10,979 | 127.1° |
| 4.00–inf | 7,224 | 127.1° |
| *different assets* | 1,827 | **126.2°** |

**The curve is flat, and it sits at the unrelated-asset reference.** Two instances
of the same asset with similar launch conditions diverge as much as two completely
unrelated objects. Compare our dataset, where divergence rose monotonically from
16.9° to 117° and the unrelated reference was 89.6° — a strongly informative
observation.

Two things follow. First, **at a two-frame observation budget this dataset's
outcomes are close to unpredictable**, so a point estimate is structurally
limited and the mean-collapse argument applies with more force here than on our
data. Second, and just as important for planning: there are **zero** pairs below
0.25 observation gap. The dataset cannot support a conditional-uncertainty
measurement by matched pairing at all — MOVi-C randomises every scene
independently, where our dataset deliberately re-ran the same object under
controlled panels. This is the same coverage limit E21 hit for orientation.

### The follow-up that rescues the interpretation

A flat curve could also mean my descriptor is simply too weak. So: give the
predictor **more observed frames** and see whether predictability rises. Outcome is
rotation over frames 12–23, so a longer prefix cannot overlap the target window.

| observed frames | rank correlation | MAE (baseline 39.8°) |
|---|---|---|
| 2 | +0.292 | 37.8° |
| 3 | +0.296 | 37.8° |
| 5 | +0.296 | 37.8° |
| 8 | +0.340 | 36.9° |
| **12** | **+0.596** | **32.1°** |

Predictability **doubles** between 2 and 12 observed frames. The outcome *is* a
function of the trajectory prefix — two frames is the binding constraint, not the
data. **This is the largest single lever the probes found, and it is an observation-
budget change rather than an architecture change.**

---

## Q2 — Should we keep the graph model? **Yes.**

Two measurements, both pointing the same way.

**Object-level summary explains very little.** Predicting total rotation from 14
object-level numbers (velocity, spin, height, shape anisotropy, proximity,
crowding, scale), 1,623 held-out objects:

| | |
|---|---|
| predict the mean | 35.5° MAE |
| object-level ridge | 34.3° MAE, rank +0.233 |

A 1.2° improvement. The coarse summary of an object's state does not determine its
outcome, which is consistent with the detail mattering — the case for a model that
can see local geometry.

**Contact is extremely localised.** Over 268 objects, 68% touch another object at
some point. Of those, the peak fraction of their *own* points involved in contact:

- median **1.6%**
- 90th percentile **4.6%**

Local message passing is well motivated: interaction is a small patch, not a global
effect. But the same number is a warning. At a median of 194 points per object,
1.6% is about **three points** — which is precisely FIGNet's argument that
node-based collision detection misses collisions on sparse meshes, and a concrete
reason to prefer an implicit-surface (SDF) contact test over point-to-point
distance.

---

## Q3 — What does DINO carry? **Nothing measurable here.**

Same holdout, predicting total rotation:

| features | dims | MAE | rank correlation |
|---|---|---|---|
| predict the mean | — | 35.5° | — |
| object-level kinematics | 14 | **34.3°** | **+0.233** |
| DINO only | 384 | 37.6° | +0.097 |
| both | 398 | 36.6° | +0.158 |

DINO alone is **worse than predicting the mean**, and adding it to kinematics makes
things worse rather than better — the signature of 384 dimensions with no signal.

And DINO dissimilarity does not track outcome divergence across 4,273 cross-asset
pairs: **+0.013** raw, **+0.013** with the observation gap held fixed.

**The caveat matters and should travel with the result.** This tests
*object-averaged* DINO predicting a *scalar* rotation magnitude. It does not test
per-point DINO features feeding a graph, which is how the model actually uses them,
and averaging 384-d features over an object destroys the spatial structure that
might carry the signal. It also would not detect information about rotation *axis*
or about material properties. A fair test needs the features in the architecture
they were designed for.

What can be said: there is no evidence here that DINO carries object-level physics
information about how much something rotates.

---

## Bonus — does neighbour information help? **Not detectably, and my probe is inadequate.**

The direct test behind the multi-object extension. Fixed 2-frame budget; only the
feature set changes.

| features | dims | MAE | rank correlation |
|---|---|---|---|
| predict the mean | — | 39.8° | — |
| this object only | 11 | 37.8° | **+0.292** |
| 3 nearest neighbours only | 24 | 38.1° | +0.263 |
| object + neighbours | 35 | 38.0° | **+0.286** |

Neighbour state is worth **−0.006** rank correlation. On the 2,497 objects with a
close neighbour at frame 0 it is worth **−0.034** — still nothing.

**I do not trust this result, and the reason is worth stating.** Contact is a
discontinuous function of geometry, and a linear model on hand-crafted
centre-distance and relative-velocity features is a poor probe for it. I ran an MLP
as a control, and it came back **worse than the linear model** (+0.238 against
+0.292 on own features), so it is overfitting and cannot adjudicate either.

Neither probe is an adequate test. What the two results *jointly* suggest is that
the information which more frames supplies is **not** in the initial configuration
— it is in watching the interaction unfold. But a graph network with learned
contact features is the real test, and it has not been run.

---

## What this means for the plan

**Keep:** the graph model, with an SDF-based contact test rather than point-to-point
(Q2 — contact is ~3 points wide at this density). The discrete K-way mixture over a
generative head, on our existing Stage 5 evidence. The sealed-test discipline.

**Reconsider:** the observation budget. Two frames → more frames doubled
predictability, which is a larger measured effect than anything else here and
cheaper than the multi-object rewrite. If the goal is a more capable model, this is
the first thing I would change.

**Demote:** the DINO pathway, pending a fair test in the architecture it belongs to.
It is in the project's name, so this deserves a proper per-point evaluation rather
than being dropped on an object-averaged probe.

**Unresolved:** whether multi-object information helps. Both probes were inadequate,
and the honest next step is the oracle-obstacle experiment already proposed — feed
ground-truth neighbour trajectories into the real architecture and measure the
gain. That is a nonlinear, learned test, and it is the one that should gate the
5-week extension.

### Suggested order

1. **Oracle obstacles** in the current architecture — gates the multi-object work.
2. **Observation-budget sweep** (2 / 4 / 8 frames) — the largest measured lever,
   and it needs no architecture change beyond the input encoder.
3. **Per-point DINO ablation** on Kubric — settles Q3 fairly.
4. Multi-object build, if and only if (1) justifies it.
