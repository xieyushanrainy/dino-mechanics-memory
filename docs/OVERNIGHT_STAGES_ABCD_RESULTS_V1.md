# Four attempts at the rotation problem: stages A–D

**Date:** 2026-09-30 · **Runs:** `runs/overnight_v1/` · **Sealed test:** never touched

The two goals, restated: reduce rotation error, and stop the model predicting
resting poses that are physically impossible (an object balanced on a corner, or
tipped past the point where it would topple). Four ideas were run back to back.
One of them works.

| stage | idea | verdict |
|---|---|---|
| **D** | roll the predicted pose downhill on its own potential energy, at inference | **works** — impossible poses 69% → 5%, and rotation error *falls* 1.7° |
| **B** | predict *which face is down* as a classification over enumerable resting poses | partial — 100% physically valid by construction, but 25° worse than regression |
| **C** | predict the resting pose first, then interpolate to it | closed — the ceiling is real (23.7°) but the restructure alone costs 2.6° |
| **A** | split the error into tilt and heading to find which axis is recoverable | refuted its own hypothesis — the model fails worst at the *easier* axis |

Definitions used throughout. **Tilt** is the part of a rotation error that changes
which way is down; **heading** is the part that is a spin about the vertical.
**Support margin** is the signed distance from the centre of mass, projected onto
the ground, to the edge of the polygon the object is standing on, in object radii:
negative means inside the footprint and therefore stable, positive means the object
would topple, so a positive margin is a physically impossible resting pose.
**Unstable %** is the fraction of resting frames with a positive margin.

---

## Stage D — energy descent at inference. This is the result.

A resting object sits at a local minimum of its centre-of-mass height. So take the
predicted pose, seat the object on the ground (shift it so its lowest point touches
the plane), and roll it downhill on that height by gradient descent on three
rotation parameters. No training, ~120 steps per frame, runs on CPU.

104 validation episodes, resting window:

| arm | unstable | mean margin | rotation error |
|---|---|---|---|
| regression model (baseline) | 69% | +0.178 | 51.53° |
| **seated descent** | **5%** | **−0.262** | **49.85°** |
| seated + momentum & noise | 0% | −0.307 | 55.04° |

Two things to notice.

**Plain descent improves both goals at once.** Impossible resting poses fall from
69% to 5%, and rotation error drops 1.68° rather than rising. Nothing else in this
campaign has moved both numbers in the right direction. The reason it is free is
that the model's implausible poses are *also* wrong poses: rolling the object to
where it would actually settle moves it toward the truth, not away from it.

**The momentum-and-noise arm is not worth it.** It reaches 0% unstable, but buys
the last 5 percentage points for +3.5° of error. The noise is there to escape
balanced poses, which are stationary points where the height gradient vanishes —
and it does escape them, but it lands somewhere arbitrary. Use plain descent.

Why this succeeded where six attempts to *learn* stability as a training loss all
failed: the search is three-dimensional and the landscape is an explicit physical
quantity, rather than million-dimensional with the barrier sitting between the
network's weights and the goal.

**Caveat before this replaces the existing fix.** The project already has a
discrete stable-pose projection that tips the object about its contact edge, and it
reported unstable 46.6% → 28.7% on *its own* measure. That is not the same base as
the 68.6% above, so the two cannot be compared as written. Re-measure the discrete
projection under E27's metric before claiming descent is the better of the two.

## Stage B — classify the resting pose. Valid, but less accurate.

A rigid body at rest is not at a free point in rotation space: it lies on one face
of its convex hull, and only on a face whose footprint contains the projected
centre of mass. That makes "which pose" a **classification** problem, and a softmax
cannot average two answers into an impossible midpoint — which is the mechanism
behind the 43–45° plateau.

The enumeration was validated first: correct on cube, brick and tetrahedron, and
the true resting pose of a real episode lies within a median 5.0° of some candidate
(94% within 15°). A scoring head reads the frozen trunk's features and ranks the
candidate set.

208 validation episodes, 112 objects:

| method | tilt error | full rotation error | unstable | top-1 |
|---|---|---|---|---|
| regression model (baseline) | 34.25° | 50.81° | — | — |
| geometry only (deepest margin) | 97.13° | — | 0% | — |
| **classifier, stable candidates only** | 59.27° | 78.28° | **0%** | 48.1% |
| classifier, all candidates | 61.89° | 80.06° | 55% | 20.2% |
| quantisation floor (stable-only) | 19.58° | — | — | — |

What this says. The head *does* learn real signal — it beats the geometry-only
baseline, which just picks the most deeply stable face, by 38°. And the plausibility
guarantee holds absolutely: filtering to stable candidates makes an impossible pose
unrepresentable, not something to repair afterwards. But at 48% top-1 accuracy it is
wrong half the time, and a wrong discrete choice is a large error, so it loses to
regression by 25°.

Two obstacles worth recording. Filtering to stable candidates cut the median
candidate count from 30 to 7 and raised top-1 from 20% to 48%, but it also raised
the **quantisation floor** — the error you get even when you pick correctly — from
11.4° to 19.6°, because the best stable candidate is often further from the truth
than some unstable one. And top-1 accuracy *degraded* with training (56.7% at epoch
100 → 49.5% at 200 → 48.1% at 300) while the loss fell 0.82 → 0.39: the head is
overfitting, on 112 objects.

## Stage C — predict the endpoint, then interpolate. Closed.

The model rolls 59 frames forward and hopes the last is plausible, so error
accumulates toward exactly the frames we care about. Inverting that means predicting
the resting pose and interpolating to it. The decisive arm hands the interpolation
the **true** endpoint, which measures the ceiling of the idea independently of
whether the endpoint is predictable.

208 validation episodes:

| arm | all frames | resting | unstable |
|---|---|---|---|
| regression model (baseline) | 41.74° | 50.91° | 62% |
| SLERP to the **true** endpoint (ceiling) | 18.08° | 2.59° | 9% |
| SLERP to the model's own endpoint | 44.31° | 50.96° | 64% |

The ceiling is large: a perfect endpoint, geodesically interpolated on the model's
own predicted rest timing, is worth 23.7° over the whole trajectory. Note also that
it drops unstable to 9% — independent confirmation that the impossible poses come
from the predicted endpoint, not from anything the interpolation does.

But the same-information arm *costs* 2.6°. Restructuring alone buys nothing, so the
entire gain is contingent on predicting the endpoint better — which is stage B's
job, and stage B is 25° short. Read together: the endpoint-first route is real but
gated behind a problem we have not solved. Not worth building on now.

## Stage A — tilt versus heading. Hypothesis refuted.

The hypothesis was that heading (spin about the vertical) is fundamentally
unpredictable, tilt is learnable, and the plateau is mostly the model being scored
on an axis that carries no information — in which case reporting tilt alone would
show the model is better than it looks.

The floor is measured from pairs of episodes whose observed histories are nearly
identical: whatever they disagree on afterwards is irreducible.

| observation gap | pairs | full | tilt | heading |
|---|---|---|---|---|
| 0.00–0.25 (near-identical) | 126 | 16.95° | 15.45° | 4.41° |
| 0.25–0.50 | 65 | 20.89° | 15.98° | 10.23° |
| 0.50–1.00 | 315 | 40.74° | 31.36° | 19.60° |

Model error at rest: full 50.91°, tilt 36.38°, **heading 27.36°** — heading is 54%
of it. Resting heading concentration is 0.101, i.e. resting headings really are
close to uniform across the dataset.

So the hypothesis is backwards. Heading contributes only 4.4° of the 16.9°
irreducible floor (26%), yet the model is 6.2× above that floor on heading, against
2.4× above on tilt. **Heading is the more learnable axis and the model fails at it
worse.** That is not a measurement artefact to discount — it is an unexploited
target. The reason is visible in the mechanism: heading is periodic, its modes are
spread around the full circle, and averaging over them collapses hardest. It is
exactly where a discrete or multi-modal head should pay off most, and exactly the
axis stage B's classifier throws away (its candidates fix which face is down and
leave heading arbitrary).

---

## Where this leaves the two goals

**Impossible resting poses: effectively solved.** Plain seated descent at inference
takes unstable from 69% to 5% while *reducing* rotation error. Adopt it as the
default post-process; use stage B's stable-candidate filter only if a hard 0%
guarantee is needed.

**Rotation error: still the plateau.** Stage D's 1.7° is real but small. Stage C
proves 23.7° of headroom exists at the endpoint and stage B proves we cannot
currently claim it. No stage contradicted mean collapse.

### Suggested next, in order of expected value per hour

1. **Energy as a selector over the mixture head.** This is the one genuinely new
   idea the four stages produced. The best-of-K mixture reaches 30.34° while its
   committed answer sits at 43–45°; the gap has always been that nothing can *pick*
   the right head. Stage D gives a picker that needs no learning: run seated
   descent on each of the K predictions and choose by final seated height and
   support margin. Physics supplies the selection signal the network could not
   learn. No training, a few hours to build and measure.
2. **Descend on every contact frame, not just the resting window.** One flag, and
   it tests whether the 1.7° gain extends to the bounce phase.
3. **Attack heading directly**, given stage A. A circular head over heading — von
   Mises mixture, or a discrete bin classifier — targets 54% of the resting error on
   the axis with the lowest irreducible floor. This is the strongest remaining lead
   on the error goal.
4. **Re-measure the existing discrete projection under E27's metric**, so the two
   plausibility fixes are comparable and only the better one ships.

Stage B is not worth more training in its current form: it is overfitting 112
objects, and its quantisation floor means even a perfect classifier stops at 19.6°
tilt.

### Cost

| stage | wall clock | training |
|---|---|---|
| A | 6 min | none |
| B | 42 min | 2 × 300 epochs, scoring head only, trunk frozen |
| C | 3 min | none |
| D | 5 min | none |
| **total** | **~66 min** | well inside the 24-hour budget |

Three of the four needed no training at all, which is why the projected budget
overshot by more than an order of magnitude.
