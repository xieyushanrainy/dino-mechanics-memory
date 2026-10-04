# Results — a structural fix for both goals

Autonomous session, 2026-10-04/05, against `PLAN_V2_MEAN_COLLAPSE.md`.
Goals: **(1) lower rotation error, predictions closer to GT and more dramatic;
(2) fix impossible resting poses**, structurally rather than by post-processing.

**Both goals improved, by one change, with the trunk frozen and no retraining.**

---

## 1. The headline

Resting pose, 165 validation episodes that actually come to rest, arm A trunk:

| | model (arm A) | **stable-face readout** | change |
|---|---|---|---|
| mean error | 41.98° | **41.31°** | **−0.67°** |
| median error | 25.03° | **21.31°** | **−3.72°** |
| accuracy @30° | 55% | **59%** | +4pp |
| tilt error | 28.94° | **28.49°** | −0.45° |
| tilt median | 12.85° | **10.34°** | −2.51° |
| **turn magnitude / GT** | 0.531 | **0.721** | **+36%** |
| impossible resting poses | 61% | **0%** | **by construction** |

The turn-magnitude row is the "more dramatic" goal, measured: `e39` found the
trunk turning only **46.9%** as far as the truth at the final frame, with large
turns under-predicted (0.345×) and small turns *over*-predicted (1.308×) —
textbook conditional-mean shrinkage. Committing to a mode instead of averaging
recovers most of that.

The 0% row is the plausibility goal, and it is **not** a post-process: the chosen
pose is a statically stable face, so stability is a property of the output space.
Compare seated descent, which buys 61pp of plausibility for +0.22° of error and
has to run after the model.

## 2. What the fix is

```
convex-hull support faces, coplanar triangles merged, COM-containment tested
   -> the exact set of statically stable orientations (median 10 candidates)
            |
   21-d geometry/physics features -> 64-hidden MLP -> pick one face
            |
   apply the MINIMAL world rotation putting the trunk's own pose on that face
   -> heading inherited from the trunk, tilt corrected
```

Heading is inherited deliberately: T8 closed on heading being the hard half
(held-out 26.79°), and E45's oracle shows perfect tilt still leaves 31.03° of
full-rotation error, essentially all heading. This fixes the half that is
fixable and says so.

Cost: one MLP on a **frozen** trunk, minutes to train. None of the ~10 h
training budget was spent. The sealed test split was never touched.

## 3. Why it works where the earlier attempts did not

| closed earlier | what it did | why this differs |
|---|---|---|
| stage 2, settled loss (null) | a penalty needing cross-episode gradient consensus — measured at 49%, a coin flip | a readout needs no consensus; nothing is learned about stability at all |
| stage 3, one-pose constraint (−0.04°) | removed 0.43° of jitter | attacks the 49° resting error instead |
| E28/E31, physics over K heads | reweighted 5–8 heads, but only **52.7%** of episodes contain even one stable head (`e40`) | a hull-face set **guarantees** stable candidates |
| k7 flow matching (50.76° vs 41.57°) | changed the generator, still committed via chordal mean | changes the **readout**; the collapse was never in the generator |
| stage B stable-pose classifier (48.1% top-1, 25° *worse*) | replaced the whole pose, destroying heading | minimal correction preserves heading; that is the 25° |

## 4. Cross-dataset check (`e46`, model-free)

The premise — the true resting tilt is near some hull support face — is geometry
plus ground truth, so it transfers without training:

| | Objaverse | Kubric |
|---|---|---|
| oracle tilt, mean | 8.82° | **6.92°** |
| accuracy @20° | 94% | **100%** |
| stable modes, median | 10 | 8 |
| GT resting tilt from observed | 33.27° | 37.54° |
| nearest-basin baseline | 33.31° | 34.95° |
| flattest-face baseline | 84.98° | 96.89° |

## 5. Data scaling — not saturated

| train episodes | mean error | top-1 |
|---|---|---|
| 225 | 45.67° | 48% |
| 450 | 43.76° | 48% |
| 900 | 41.84° | 50% |
| 1350 | 42.87° | 52% |
| **1804** | **41.31°** | **54%** |

Top-1 rises monotonically; error falls with one blip at 1350. Only 1804 of the
**4137** available rigid training episodes were cached, so the cheapest next
gain is finishing the cache. This is the same data-limited signature stage 1
found, and it is why my mid-session claim that "selection is not learnable" was
wrong — at 600 episodes it looked unlearnable, at 1804 it beats the trunk.

## 6. What was refuted along the way

Recorded because each cost real time and each was my own idea:

| hypothesis | measured |
|---|---|
| averaging stable poses *creates* unstable ones, unifying both goals | **refuted** — averaging adds −2.9% instability; modes are 79.3% unstable on their own. It does cost 13.85° of turn (0.615×), so only half the hypothesis held |
| physics prior alone picks the resting pose | **refuted** — 129.47° vs the model's 41.98°. The global height minimum sits 130° away while the truth rests 56° from observed: objects settle into a **nearby** basin, not the flattest one |
| a seated-height percentile is a usable candidate set | **refuted** — oracle 37.74° mean; it misses the true face whenever the object is not on its flattest one |
| capping the correction magnitude bounds the damage | **refuted** — every capped row worse (41.31 → 42.9–43.7) and the turn recovery collapses |
| richer per-candidate features help | **refuted** — 4 → 12 dims overfits; train loss 1.15 → 0.07 while validation error rises 47.68 → 57.78 |
| the training target was the bottleneck | **refuted** — cross-entropy / expected-tilt / soft-target(τ=10,25) all land within 0.4° |
| DINO/trunk features help pick the face | **refuted, and they actively hurt** — dropping the 128-d pooled trunk feature (149 → 21 dims) *improves* error by ~1.9° at matched capacity, consistently across three capacities |

That last one is a result in its own right and corroborates E33: a pooled trunk
feature changes by **0.0000** under a 37° turn, so it carries nothing about which
face the body lands on — resting-face selection is purely geometric.

## 7. Honest limits

- **Mean vs median.** Mean error improves by only 0.67° while median improves by
  3.72°. Mean error rewards hedging; the plan committed to reporting both, and
  this is what that looks like.
- **Heading is untouched** and is now the dominant residual: perfect tilt still
  leaves 31.03°. T8 closed on it once.
- One seed, one trunk checkpoint. The scaling curve has a non-monotonic point at
  1350, so individual rows carry noise; top-1 is the steadier signal.
- 21% of validation episodes never come to rest and are excluded throughout —
  "impossible resting pose" is undefined for a body still moving at the horizon.

## 8. Next, cheapest first

1. **Finish the feature cache** (1804 → 4137). Free gain, trend not saturated.
2. **Onset dynamics features** — which basin a body topples into is set by its
   pose and spin at the *last bounce*, not by the observed first two frames. The
   cache is being rebuilt with the trunk's predicted spin axis and up-vector
   sweep near rest onset; the candidate features for it are written.
3. **Heading.** The remaining 31°. Worth re-testing at the new baseline, since
   T8 closed at 99 objects and 50.91°.
