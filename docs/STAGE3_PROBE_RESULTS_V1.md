# Stage 3 probe — the gate fired, and found a bug in the shipped pipeline

`probes/e37_rest_onset.py`, 208 validation episodes, arm A (step 24750).
No training. Plan: `EXECUTION_PLAN_STAGE3_V1.md`.

**Outcome: stage 3 is closed by measurement. Do not spend the 10 hours.**
The probe also found that the resting window used by the shipped seated-descent
pipeline is wrong in 45% of episodes, which is a separate and fixable problem.

---

## 1. The ceiling is ~0.1°, and that is a bound

| | |
|---|---|
| baseline, all frames | **40.28°** |
| one pose after a perfect GT onset | **40.24°** (delta **−0.04°**) |
| within the resting span | 49.28 → 49.22 (delta −0.06°) |
| before onset (must not move) | 37.07 → 37.07 (delta **+0.00°**) |

The plan's gate was "oracle ceiling < ~0.3° ⇒ report, do not train". It is −0.04°.

This is not a noisy estimate that a better implementation could beat. Raw
frame-to-frame rotation change inside the true resting span is **0.43° mean, 1.07°
mean-of-max**. Replacing those frames with their own chordal mean can move any one
frame by at most about that much, so **no implementation of stage 3 can be worth more
than ~0.4° inside the rest span, or ~0.1° overall.** The measured −0.06° sits where
that bound says it must. The two numbers agreeing is the consistency check that this
is a real result and not an exporter bug.

The pre-onset delta of exactly +0.00° also confirms the constraint is correctly
scoped — it is not stage C in disguise. That part of the design worked; it just has
nothing left to win.

## 2. Why the premise was right and the stage still fails

"A resting object has one pose" is true, and the model does violate it. The violation
is simply **0.43°** on top of an error of **49.28°**. Stage 3 removes the 0.43° and
leaves the 49°. Making a wrong pose *consistently* wrong is not progress.

The error is concentrated exactly where stage C said it was:

| | error |
|---|---|
| before rest onset (the bounce) | 37.07° |
| after rest onset (the resting pose) | **49.28°** |

The resting pose is the worst part of the trajectory, and stage C's oracle endpoint was
worth 23.7°. That headroom is about **which** pose, not about **pose consistency**.
Stage 3 was aimed at consistency, so it cannot reach it. My framing of this stage as
"the only genuine trunk-structure change" conflated a structural defect being real with
it being expensive — it is real and it costs 0.43°.

## 3. The bug: the shipped resting window is wrong 45% of the time

`export_best_pipeline.py:251` assumes the last 10 frames are resting. Measured against
derived onset at a 1.0° tolerance:

| | |
|---|---|
| onset ≤ T−10, window sits inside rest | 115/208 (**55%**) |
| onset > T−10, window contains moving frames | 93/208 (**45%**) |
| in those 93, moving frames swallowed by the window | mean **7.4** of 10, max **9** |
| episodes that never reach rest within the horizon | 43/208 (**21%**) |

So in nearly half of all episodes the "resting segment" is mostly moving frames, and
settle-once broadcasts a single settled pose across them. §6 measures what that
actually cost: for the error numbers, almost nothing — the damage is bounded at 0.40°
and measured at 0.01°. The 21% that never rest are the part that mattered.

Onset thresholds, for the record:

| tolerance | median onset | min | max | never rest |
|---|---|---|---|---|
| 0.5° | 49 | 4 | 58 | 62/208 |
| 1.0° | 47 | 4 | 58 | 43/208 |
| 2.0° | 43 | 4 | 58 | 38/208 |

Onset varies from frame 4 to 58, so "the last 10 frames" was never going to hold.

## 4. What to do instead

1. **Fix the window in the deterministic pipeline** (cheap, no training). Replace the
   hardcoded `frames - 10` with the derived onset from this probe, and re-measure
   stage D. This serves the actual goal — impossible resting poses — and the 21% of
   episodes that never settle should be excluded rather than force-settled.
2. **Do not train stage 3.** The 10 hours are better spent on something whose ceiling
   is not bounded at 0.1°.
3. **The open question is which resting pose, not how consistent it is.** That is the
   selection problem, closed twice (E16/E17/E28/E31) on 99 rigid training objects, and
   stage 1 moved the baseline from 50.91° to 40.36° — so those closures are the ones
   worth re-testing, not this stage.

## 5. Cost of finding this out

One probe, no training. The plan it gates would have cost ~10.1 h.

---

## 6. Re-measuring stage D on the corrected window — a headline claim withdrawn

Two controls on arm A through `e29`, with `--window derived` and a matched
`--window rest --skip-never-rest`, so window and episode set are separated:

| arm | rest window (84 ep) | derived onset (84 ep) |
|---|---|---|
| baseline | 63%, 43.45° | 61%, 43.55° |
| projection | 50%, +0.44° | 48%, +0.52° |
| **seated descent** | 2%, **+0.22°** | 3%, **+0.21°** |
| descent + projection | 3%, +0.62° | 3%, +0.58° |
| descent + noise-kick | **0%**, +1.07° | **0%**, +0.98° |

**The window makes no difference** (+0.22 vs +0.21). The 0.40° bound in §4 was right,
and fixing the window is hygiene, as first thought.

**What mattered is the 21% that never rest.** Decomposing the −0.46° that the
104-episode run reported:

| | baseline | descent | delta |
|---|---|---|---|
| all 104 | 50.00° | 49.54° | **−0.46°** |
| the 84 that rest | 43.45° | 43.68° | **+0.22°** |
| the 20 that never rest | 77.47° | 74.16° | **−3.30°** |

Seated descent's entire apparent error benefit came from episodes **where its premise
does not hold**. For an object still tumbling at the horizon the model is 77.5° wrong,
so stamping any statically stable pose onto the final frames lands closer to truth and
wins 3.30° — on episodes where "impossible resting pose" is not even defined.

**So this claim is withdrawn:** *"descent takes 59% → 0% while improving rotation
error."* The honest statement is:

> On episodes that actually come to rest, seated energy descent takes impossible
> resting poses from **61% to 3%** (0% with the noise-kick) at a cost of **+0.22°**
> (+1.07° with the kick). It buys plausibility with error; it is not free.

This does not sink the method — trading 0.2° for 61pp of physical plausibility is a
good trade, and it remains the only thing in this project that fixes impossible poses
at all. It changes how it must be reported.

`--skip-never-rest` was added so the two windows could be compared on one episode set;
without it the window change and the episode change were confounded, and my first
reading of these numbers wrongly attributed the flip to the window.
