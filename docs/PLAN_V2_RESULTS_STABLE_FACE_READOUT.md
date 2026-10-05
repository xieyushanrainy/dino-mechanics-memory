# Stable-face readout — RECORDED AS A FALLBACK, not the chosen path

> **STATUS, 2026-10-05: kept on the shelf.** This works on the mean and is the
> best inference-time result in the project, but three measurements below make it
> unsuitable as the headline, so the work moved to putting the correction inside
> training instead. Read §9 before quoting any number from here.

Autonomous session, 2026-10-04/05, against `PLAN_V2_MEAN_COLLAPSE.md`.
Goals: **(1) lower rotation error, predictions closer to GT and more dramatic;
(2) fix impossible resting poses**, structurally rather than by post-processing.

**Both goals improved, by one change, with the trunk frozen and no retraining.**

---

## 1. The headline

Resting pose, 165 validation episodes that actually come to rest, arm A trunk:

| | model (arm A) | **stable-face readout** | change |
|---|---|---|---|
| mean error | 41.98° | **40.10°** | **−1.88°** |
| median error | 25.03° | **21.31°** | **−3.72°** |
| accuracy @30° | 55% | **59%** | +4pp |
| tilt error | 28.94° | **26.29°** | **−2.65°** |
| tilt median | 12.85° | **9.95°** | −2.90° |
| **turn magnitude / GT** | 0.531 | **0.754** | **+42%** |
| impossible resting poses | 61% | **0%** | **by construction** |
| top-1 face accuracy | — | 59% | chance ≈ 10% |

Best configuration: 21 geometric features (no trunk feature), 64 hidden, weight
decay 0.01, soft-target loss at τ=10, onset-dynamics candidate features, the
full cache of **3486** resting training episodes, best-validation early stopping
at step 12000.

That step count is the real optimum, not a budget artefact: the 12 000-step run
peaked at its own final step, so it was re-run to 40 000 and peaked at step
12 000 again with an identical 40.10°. Training longer only overfits.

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

| | Objaverse | Kubric (full split) |
|---|---|---|
| episodes scanned | 208 | 1193 |
| episodes that rest | 165 (79%) | **120 (10%)** |
| oracle tilt, mean | 8.82° | **7.41°** |
| oracle tilt, median | 7.79° | 7.22° |
| **accuracy @20°** | 94% | **99%** |
| stable modes, median | 10 | 7 |
| GT resting tilt from observed | 33.27° | 33.89° |
| nearest-basin baseline | 33.31° | 29.61° |
| flattest-face baseline | 84.98° | 77.38° |

The premise transfers: on a second dataset the exact stable set covers the true
resting tilt within 20° in **99%** of episodes.

**But read the rest-rate row.** Kubric's horizon is 24 frames against
Objaverse's 59, so **90% of its episodes are still moving at the end** and are
excluded. A first pass over 200 episodes gave only n=27, which I reported as a
clean validation without the caveat; the numbers above are the full-split rescan
at n=120. Two consequences: the Kubric column is now a real sample, and Kubric
is a poor host for this question at all — the object of study barely exists
there, so using it would need a longer horizon.

## 5. Data scaling — not saturated

| train episodes | mean error | top-1 |
|---|---|---|
| 225 | 45.67° | 48% |
| 450 | 43.76° | 48% |
| 900 | 41.84° | 50% |
| 1350 | 42.87° | 52% |
| 1700 | 41.78° | 54% |
| 2000 | 41.19° | 55% |
| **3486 (full)** | **40.10°** | **59%** |

Top-1 rises monotonically throughout; error falls with one blip at 1350. The
full cache covers all 4137 rigid training episodes, of which 3486 come to rest.

This is the same data-limited signature stage 1 found, and it is why my
mid-session claim that "selection is not learnable" was wrong — at 600 episodes
the learned selector's tilt was worse than the trunk's own, and at 3486 it beats
it by 2.65°. The curve has not visibly flattened even at the full dataset, so
more episodes would likely still pay; that now needs more data, not more cache.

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

1. ~~Finish the feature cache~~ — **done.** 3486 resting episodes from all 4137;
   worth −1.88° against the trunk, and the scaling curve is still not flat, so
   the next gain needs new episodes rather than more caching.
2. ~~Onset dynamics features~~ — **done, and confirmed.** Which basin a body
   topples into is set by its pose and spin at the *last bounce*, not by the
   observed first two frames, so the trunk's predicted spin axis and up-vector
   sweep near rest onset were added as candidate features. Matched at 1500
   training episodes they help on every metric:

   | | error | tilt | median | acc@30 | turn/GT | top-1 |
   |---|---|---|---|---|---|---|
   | without | 42.65° | 30.29° | 23.24° | 56% | 0.684 | 50% |
   | **with** | **42.23°** | **29.81°** | **21.31°** | **59%** | **0.714** | **53%** |

   This is the second confirmed hypothesis of the session, against eight refuted.
3. **Heading.** The remaining 31°. Worth re-testing at the new baseline, since
   T8 closed at 99 objects and 50.91°.

---

## 9. Why this is a fallback and not the answer

Three findings, all from trying to render it, that the aggregate numbers hid.

### 9.1 The mean improves; the median does not

Over the 81 validation floor rollouts that come to rest:

| | |
|---|---|
| mean gain | **+1.93°** |
| **median gain** | **−0.42°** |
| rollouts improved | 46% |
| **rollouts made worse** | **54%** |

The mean is carried by a few large corrections to badly wrong poses (+48.9, +45.1,
+33.4, +27.7). Reporting 41.98 → 40.10 without this distribution was reporting the
favourable half of a high-variance intervention.

### 9.2 There is an error floor near 8°, so it damages what was already right

The correction snaps the pose exactly onto a hull support face, but a true resting
pose sits **8.82°** off the nearest face on average. So below roughly 8° of trunk
error the correction can only push the pose away:

| rollout | error | stability |
|---|---|---|
| b4eaea51 r7 | 1.3° → **9.7°** | stable → **unstable** |
| a40e516e r7 | 0.9° → **7.8°** | stable → **unstable** |
| ec7c470b r4 | 1.3° → **9.3°** | stable → **unstable** |
| 6865dfe0 r1 | 3.6° → **17.2°** | stable → stable |

This also explains why the *oracle* face measured 47.9% unstable under
`frame_margin` while ground truth measured 7.9%: exact face alignment plus the
model's own centre of mass is not what a real resting pose looks like.

### 9.3 The correction injects rotation the dynamics never had

Per-frame rotation step for `052d0c1d` rollout 1, degrees:

| frames | trunk | readout (ramp 5) | ground truth |
|---|---|---|---|
| 28–42 | 0.1–0.6 | 0.1–0.6 | 0.4–0.9 |
| 43–47 | 0.3 | **15.9** | 0.5–1.1 |
| 48–58 | 0.3–1.0 | **0.00** | 0.1–0.6 |

The visible artefact — a pause then a sudden turn — is literally the construction:
a 5-frame forced slerp, then a segment frozen to one constant pose.

Both seams can be reduced. Easing over 20 frames drops the peak step 15.96 → 4.27°,
and applying the correction as a rigid delta instead of a replacement (`--settle-mode
offset`) restores micro-motion, 0.00 → 0.3–1.05° against ground truth's 0.1–0.6°, at
a cost of about +1.3° error. Neither removes it, and the reason is quantitative:

> **the correction is 83° of rotation, while the true trajectory contains only about
> 20° over the same frames.** It is 4× the entire remaining real rotation.

No distribution of that over the window can look physical. Spreading it converts a
snap into an unnaturally steady 4°/frame drift.

### 9.4 What that means

The readout is a post-hoc pose substitution: it changes *where* the body ends up
without changing *how* it gets there. The 8° floor, the damage to good cases, and
the visible seam are three faces of that one fact. Calling it a "structural fix" in
§1 was too strong — the candidate set is physically constrained, but the application
is still inference-time.

Keep it as a fallback: it is the best inference-time resting-pose result here, it
costs no training, and §1's gains are real on the mean. The chosen direction is now
to make the trunk's own trajectory land correctly, so that no correction is needed.
