# Round two: physics selection, heading, and the plausibility shootout

**Date:** 2026-09-30 · **Runs:** `runs/round2_v1/` · **Probes:** E28–E31, E24 re-run
**Sealed test:** never touched. No arm below uses ground truth at inference except
the explicitly labelled oracles.

Four ideas from `ROTATION_STATE_AND_TO_TRY_V1.md`, plus one follow-up the results
forced. One is a deployable win, one is a large confirmed ceiling we cannot reach,
and three are clean negatives.

| | Idea | Verdict |
|---|---|---|
| **T3** | Projection vs descent under one metric | **descent wins outright**; best config gives **0% impossible poses at −1.63° error** |
| T4 | Descent beyond the resting window | closed — error *rises* +1.45° during contact |
| T1 | Energy as a mixture selector | beats chance for the first time (+6.9°), still loses to averaging |
| T1b | Energy as a mixture *weighting* | redundant with descent; gain vanishes once descent is applied |
| T2 | Circular head on heading | ceiling confirmed at **+16.16°**, but no head recovers more than ~1.5° of it |

---

## T3 — the plausibility shootout. This is the deployable result.

The problem was that two fixes claimed the same win on incompatible measurements.
Tracing the provenance settled why: the projection's **46.6% → 28.7%** was measured
on the **angular contact expert**, with a different rest rule and the older
`support_margin` surrogate — a different model *and* a different metric from
E27's 68.6% → 4.8%. Neither number was wrong; they were never comparable.

E29 puts every arm through one margin function, one pool, one window, one averaging
rule. 104 validation episodes, resting window:

| arm | impossible poses | mean margin | rotation error |
|---|---|---|---|
| regression model (baseline) | 69% | +0.178 | 51.53° |
| discrete stable-pose projection | 57% | +0.112 | −0.28° |
| seated energy descent | 5% | −0.262 | **−1.68°** |
| descent, then projection on residual | 7% | −0.252 | −1.36° |
| **descent, then noise-kick on residual** | **0%** | **−0.280** | **−1.63°** |

**The recommended configuration is the last row: zero physically impossible resting
poses, at a rotation error 1.63° *below* the uncorrected model.** The composite works
because plain descent stalls on balanced poses — stationary points where the height
gradient vanishes — and the momentum-and-noise variant escapes them but costs +3.5°
when applied everywhere. Applying it only to the ~5% of frames plain descent leaves
unstable pays that cost exactly where it is needed.

### Why the projection underperforms here, measured rather than asserted

A first version of this probe reported the projection firing on **0% of episodes**.
The cause was not a bug: the raw two-pass trunk's predicted points **penetrate the
ground plane by up to 0.4 object radii**, and the projection's final gate needs a tip
angle that is both supportable and lowers the centre of mass, which nothing satisfies
when the body is buried. The deployed pipeline never hands it such a trajectory — it
runs the non-penetration safeguard first — so every arm above runs on a trajectory
that has been through that same safeguard.

Instrumenting the projection's four gates over 42 episodes after that fix:

| gate | episodes |
|---|---|
| no unstable resting frame under its own touching-and-slow rule | 45% |
| **no tip angle is both supportable and lowers the centre of mass** | **26%** |
| fires | 29% |

That middle row is the mechanism. The projection searches **one** rotational degree
of freedom about a heuristically chosen pivot axis; when the body needs to turn about
a different axis, nothing in its 2–60° candidate list helps. Descent searches all
three. It is also worth recording that descent needed no non-penetration pre-pass at
all — it re-seats the body on the plane at every step by construction, so penetration
cannot reach it. That robustness is a property of the method, not an artefact.

## T4 — descent during the bounce. Closed, and for a good reason.

Applying the same descent to every frame *touching* the plane rather than only the
last ten:

| arm | impossible poses | rotation error |
|---|---|---|
| baseline | 73% | 41.79° |
| seated energy descent | 7% | **+1.45°** |
| descent + noise-kick | 0% | +2.42° |

Plausibility still improves, but rotation error now **rises**, where in the resting
window it fell 1.68°. That is the correct physics: mid-bounce the object genuinely is
not at an energy minimum, so relaxing it to one moves it away from the truth. Apply
descent at rest only.

## T1 — energy as a selector. First thing to beat chance, still not enough.

E15 established the mixture contains a good answer (best-of-8 30.34° against a
committed 47.49°) and E16/E17 established that learning cannot pick it — a learned
selector ran at **0.96× chance**. T1 scores each head by how far it must rotate to
reach a resting energy minimum and picks the smallest.

The pre-check first, because it could have killed the idea for free: 49% (K=5) and
73% (K=8) of episodes have at least one head resting stable before descent, 100%
after, with a mean per-head margin spread of 0.20–0.25. There is diversity to select
on.

104 validation episodes, resting window:

| arm | K=5 error | K=8 error | agrees with oracle (chance) |
|---|---|---|---|
| committed chordal mean | 54.90° | 56.05° | — |
| oracle (ceiling) | 37.55° | 34.06° | — |
| random head (chance control) | 62.71° | 72.17° | — |
| **select by descent distance** | **55.83°** | **66.55°** | **38% (20%) · 18% (12.5%)** |
| select by seated height | 62.81° | 68.64° | 22% · 19% |
| select by support margin | 59.32° | 72.88° | 22% · 12% |

**The physics score beats chance by +6.88° (K=5) and +5.63° (K=8)**, and picks the
oracle's head at 1.9× and 1.4× chance. After E16's 0.96×, that is the first
measurable selection signal in this project, and it comes from information the
network never had — the object's geometry against the ground plane, evaluated on the
output.

It still loses to the committed mean by 0.93° (K=5) and 10.50° (K=8). The reason is
not that the score is worthless but that **hard selection discards K−1 predictions**,
and averaging K noisy poses is itself a decent estimator.

## T1b — so weight instead of picking. Redundant with descent.

Weights proportional to `exp(−descent_distance / temperature)`, with the control
built into the sweep: as temperature grows the weights go uniform and the arm becomes
exactly the committed mean, so a flat curve is a clean negative.

| temperature | K=5 error | K=5 **+ descent** | K=8 error | K=8 **+ descent** |
|---|---|---|---|---|
| uniform (= committed) | 54.90° | **50.70°** | 56.05° | **50.98°** |
| 2° | 54.27° | 53.14° | 66.05° | 66.20° |
| 5° | **53.61°** | 52.52° | 62.31° | 61.12° |
| 10° | 53.82° | 52.53° | 58.33° | 56.23° |
| 60° | 54.42° | 50.80° | **55.66°** | 51.61° |
| 180° | 54.71° | 50.70° | 55.85° | 51.19° |

At K=5 weighting looks like a win — **+1.28°** over uniform — and the curve returns
to the uniform baseline at 180° exactly as constructed, so the implementation is
sound. But the third column reverses it: **once seated descent is also applied,
weighting is 1.82° worse than plain uniform.** Both mechanisms read the same physics,
so applying both double-counts it, and descent is the better way to spend the signal.
K=8 shows no gain even before descent (+0.38°).

My first verdict logic gated only on the raw gain and would have printed "physics
weighting beats uniform averaging" for K=5. That was wrong and is now fixed to gate
on the settled comparison, since descent is free and is being deployed regardless.

**Selection and weighting are now both closed, by physics as they were by learning.**

## T2 — the circular heading head. Big ceiling, no way in.

Stage A said heading sits 6.2× above its 4.41° floor while tilt sits 2.4× above its
15.45° floor, and that resting heading is marginally near-uniform (concentration
0.101) but conditionally sharp — the worst case for pointwise regression, the best
for a circular head.

The head predicts a residual heading correction with a closed form. Among rotations
about the world vertical, the one best aligning prediction to truth is
`phi* = atan2(M01 − M10, M00 + M11)` with `M = R_pred^T R_true`. Validated before
use: a pure heading offset is recovered to 6e-15°, φ* matches a 2001-point grid
search to 8e-11, and applying it never increased error in 300 random pairs.

208 validation episodes, 104 heading-resolvable (median split on a symmetry score):

| arm | error (all) | resolvable | heading error |
|---|---|---|---|
| model (baseline) | 50.91° | 49.02° | — |
| **oracle heading correction (ceiling)** | **34.75°** | 37.92° | — |
| 36-bin classifier, 20 epochs | 49.45° | 46.97° | 30.6° |
| 36-bin classifier, 300 epochs | 59.47° | 59.08° | 43.2° |
| (cos, sin) regression | 50.51–50.80° | 49.45° | 32.0° |
| constant φ (dataset prior) | 50.91° | 49.03° | 32.4° |

**The ceiling is real and large: a perfect heading correction is worth +16.16°**, more
than the 5–15° I predicted from stage A. Heading genuinely holds a third of the
resting error and it is recoverable in principle.

**Nothing learns it.** The epoch sweep shows a shallow optimum then collapse:

| epochs | 5 | 10 | **20** | 40 | 80 | 150 | 300 |
|---|---|---|---|---|---|---|---|
| error | 50.30 | 50.22 | **49.45** | 50.67 | 54.79 | 55.94 | 59.47 |

I called this a hit on the 20-epoch smoke before the sweep existed. It is not: the
best point is −1.46° against a +16.16° ceiling, it is one point on a noisy curve, and
past 40 epochs the head overfits catastrophically — the same signature as stage B,
whose top-1 accuracy also degraded with training on the same 112 objects.

The controls make this readable. The constant-φ prior scores **exactly** the baseline
(50.91°), confirming there is no marginal to exploit — as the 0.101 concentration
predicted. The (cos, sin) regression gains 0.11–0.40° where the classifier gains
1.46°, so discreteness does help, about 4×; there just is not much to help with.

**It is not the feature either.** Suspecting that a hidden state mean-pooled over
points is nearly orientation-blind, I rebuilt the head on the model's own predicted
resting rotation and on both concatenated — free, from the same cache:

| feature | best error | heading error |
|---|---|---|
| pooled hidden state | 49.45° | 30.6° |
| predicted pose (9 numbers) | 49.59° | 30.0° |
| both | 49.68° | 30.3° |

All three land in the same −1.2 to −1.5° band with a heading error barely better than
the 32.4° constant. Across three feature sets, two head types and seven training
budgets, the recoverable fraction of a 16.16° ceiling is about **9%**.

The specific conclusion: heading error is real, large and provably recoverable, and
it is **absent from the frozen trunk's representation**. Fixing it means training the
trunk against a heading-aware objective, not bolting on a head.

## T7 — is stage A's floor solid enough to build on?

The 4.41° heading floor came from 126 pairs, the thinnest bin in stage A's table, and
the whole tilt-versus-heading reading rests on it. Bootstrapped (1000 resamples):

| observation gap | pairs | tilt | 95% interval | heading | 95% interval |
|---|---|---|---|---|---|
| 0.00–0.25 | 126 | 15.4° | [12.6, 18.7] | **4.4°** | **[3.5, 5.4]** |
| 0.25–0.50 | 65 | 16.0° | [13.3, 19.0] | 10.2° | [7.7, 13.8] |
| 0.50–1.00 | 315 | 31.4° | [28.7, 34.4] | 19.6° | [17.5, 21.8] |

The intervals do not overlap and the heading floor is tight: even at its upper bound
of 5.4°, heading sits 5.1× above it against tilt's 2.4× at *its* lower bound. Stage
A's decomposition survives, which is why T2's failure is a statement about the
representation rather than about the measurement.

---

## What to do with this

**Deploy now.** Replace the discrete stable-pose projection with seated descent plus
a noise-kick on the residual, applied at resting frames only: **0% impossible resting
poses at −1.63° rotation error**, no training, no ground truth. This is the
plausibility goal met outright, on a metric that now covers both fixes.

**The register, updated.** Closed this round: energy selection (T1), energy weighting
(T1b), descent during contact (T4), and heading correction via a head on the frozen
trunk (T2). Still open, and now the only live lead on rotation error: **train the
trunk with a heading-aware objective**, since T2 proved the target is worth 16.16°
and located the failure in the representation rather than the head.

**On the error goal, honestly.** Nothing this round moved rotation error by more than
descent's 1.68°. Selection is closed by two independent routes, generation was closed
by E18, and heading is closed at the head level. The defensible position remains: the
plateau is the conditional mean of a target whose irreducible spread is 16.9–18.6°,
established rather than assumed — and the plausibility half of the project is now
solved rather than mitigated.

## Cost

| probe | what | wall clock | training |
|---|---|---|---|
| E29 | T3 + T4, both windows | ~35 min | none |
| E28 | T1, K=5 and K=8 | ~50 min | none |
| E31 | T1b, K=5 and K=8 | ~55 min | none |
| E30 | T2, 4 variants + 7-point epoch sweep + 6 feature runs | ~75 min | frozen trunk, head only |
| E24 | T7, bootstrap on the floor | ~6 min | none |

Extraction dominated E30 because the Kabsch head's SVD falls back to CPU on MPS; the
run now caches features, so further sweeps cost seconds.
