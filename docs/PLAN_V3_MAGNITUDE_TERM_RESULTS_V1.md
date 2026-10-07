# Turn magnitude: 11.62° of headroom, closed on four routes — because the input does not determine the outcome

Sessions of 2026-10-05 and 2026-10-07, against `PLAN_V2_MEAN_COLLAPSE.md` §1.1 and
the retractions in `E49_SURVIVAL_SKEW_V1.md`. Goals unchanged: **(1) lower rotation
error, predictions closer to GT and more dramatic; (2) no impossible resting
poses.** This work is entirely on goal (1), and **the net error change is zero** —
the result is a closed direction, a mechanism for why it closed, and an estimated
error floor that reframes the target.

## 1. The headline

Three results, in the order they should be read.

1. **The trained term does not work.** At weight 8 over 3000 steps it costs
   **1.24° of error** against its paired control to buy 0.108 of turn ratio, with
   all six matched checkpoints the same sign (§3). The plain objective was the
   better arm throughout — though it was not itself *improving*: continued to
   6000 steps it gains nothing measurable (§3.1).
2. **There is nonetheless 11.62° of real headroom in turn magnitude**, and 84–86%
   of it sits in a **single scalar per episode** (the ceiling below, and §4). Uniform
   correction reaches 6% of it, which is why a term that pushes everything to
   turn further could not have worked at any weight.
3. **But the ceiling is not reachable, and the reason is not predictive accuracy.**
   Thirteen per-episode features reach 23% of it, and the correction makes **78%
   of the episodes the trunk already got right worse** (§5.1). Every route tried
   fails on the same missing quantity: knowing *which* episodes are wrong. The
   trunk does not have it (+0.178 against its own error ratio) and neither do the
   features.

**So the magnitude direction is closed**, on four routes: the loss term (§2–3),
more plain training (§3.1), a global rescale and a per-episode regression (§5.1).
What remains of the 40° is the axis/heading error, 31.50° at oracle magnitude —
where T8 and E45 already placed it.

**And §5.2 answers why, on the complete dataset.** The trunk's shrinkage is the
error-optimal response to an outcome its input does not determine: nearly
identical inputs still give final poses **~34°** apart, the true turn is only ~44%
predictable, and the trunk already extracts essentially all of that — a kNN on 13
hand-made scalars scores 0.446 against the trunk's 0.419. So the 11.62° is
unreachable in principle, not merely unreached, and the implied error floor of
~24° sits against a current 40.08°. What follows is the evidence.

A note on sequencing, since it is the main process lesson here: an earlier version
of this document recommended building the regressor, and §5.1 is the 15-minute
probe that retired that recommendation before the build. Two of this session's
three wasted hours came from running training before the cheap ceiling probes;
this one went the right way round.

### The ceiling

A training-free probe (`e51`) found the 11.62°, and in the same measurement found
that almost none of it is reachable by pushing the model to turn further.

Keep each predicted rotation's **axis**, replace only its **angle**. Arm-A trunk,
3776 valid frames over the 64 curve-validation episodes:

| | error | vs trunk |
|---|---|---|
| trunk, rebuilt | 40.08° | — |
| **oracle per-frame angle** | **28.46°** | **−11.62°** |
| best single global scale (1.25×) | 39.36° | −0.72° |
| the ratio-matching scale (1.81×) | 42.19° | **+2.11°** |

The rebuild reproduces 40.08°, matching `e50`'s independent step-0 reference to
two decimals, so the log/exp round trip contributes nothing.

**Read the last two rows together.** 1.81× is what "fix the shrinkage" literally
means — the trunk turns 0.554× as far as the truth, so 1/0.554 matches the mean.
Doing it costs 2.11°. The error-optimal uniform scale is only 1.25×, and it is
worth 0.72° in a shallow basin:

| scale | 0.80× | 1.10× | 1.25× | 1.40× | 1.70× | 2.00× | 2.30× |
|---|---|---|---|---|---|---|---|
| error | 41.81 | 39.58 | **39.36** | 39.65 | 41.30 | 44.16 | 47.71 |

So magnitude error is **real and large, but conditional**. Knowing how far *this*
object turns is worth 11.62°; turning everything further by one factor is worth
0.72° and turning everything far enough to match the mean is actively harmful.

## 2. What the trained term actually did

`--magnitude-weight 8 --magnitude-form huber`, 3000 steps from the arm-A trunk at
lr 3.125e-5, against the same trunk with the term off and everything else
identical (same step-0 weights, same Adam moments, same seed, same episode
order).

| step | fit | validation | turn ratio |
|---|---|---|---|
| 0 (trunk) | ~24.7 | 40.08 | 0.554 |
| 500 | 24.10 | 42.08 | 0.641 |
| 1000 | 25.50 | 40.53 | 0.672 |
| 1500 | 26.88 | 42.45 | 0.714 |
| 2000 | 25.35 | 41.46 | 0.578 |
| 2500 | 25.09 | 40.61 | 0.683 |
| **3000** | **24.69** | **40.64** | **0.706** |

Final: 40.64° at turn ratio 0.706 — **+0.56° of error against the trunk** for
+0.152 of turn ratio. Fit error returns to 24.69, the trunk's own value, so the
mid-run rise to 26.88 was not lasting damage. §3 shows the trunk is the wrong
baseline: against the paired control the final cost is **+1.37°**.

**The curve cannot be read point to point, and I misread it three times before
accepting that.** With batch size 1, gradients clipped to norm 1.0 and lr 3e-5,
each step is a unit step in a direction set by a single episode; the model
wanders by ±1° between checkpoints. The validation set is the same fixed 64
episodes every time, so those swings are genuine model movement, not sampling
noise — which is exactly why they are not a trend. Only the level over several
checkpoints, and the arm-against-arm comparison, carry information.

### The comparison that matters

Turn ratio 0.706 is equivalent to a **1.27× global scale**. §1 measured a 1.25×
rescale of the *frozen* trunk at 39.36°. The trained arm reached the same drama at
40.64°:

| route to turn ratio ≈ 0.70 | error | training |
|---|---|---|
| multiply the trunk's angles by 1.25 | **39.36°** | none |
| train with the magnitude term at weight 8 | 40.64° | 79 min |

**Training to reach that magnitude cost 1.3° more than one multiplication.** The
term is being satisfied the cheap way — push everything further — and paying for
it in the axis, which §1 shows was the part that was already sound.

A second sign of the same thing: `fit_turn_ratio` is 0.816 against validation's
0.706. The model matches magnitude better on episodes it has seen than on
held-out ones, which is what fitting per-episode magnitudes rather than
predicting them looks like.

## 3. The control arm, and the cost measured against it

Same trunk, same step-0 weights and Adam moments, same seed and episode order,
same lr, 3000 steps — the term off. Both arms complete, `stop_reason step_cap`.

| step | mag8h | turn | control | turn | **val gap** |
|---|---|---|---|---|---|
| 500 | 42.08 | 0.641 | 40.34 | 0.565 | +1.74 |
| 1000 | 40.53 | 0.672 | 39.90 | 0.578 | +0.63 |
| 1500 | 42.45 | 0.714 | 40.62 | 0.564 | +1.83 |
| 2000 | 41.46 | 0.578 | 40.83 | 0.515 | +0.63 |
| 2500 | 40.61 | 0.683 | 39.39 | 0.562 | +1.22 |
| 3000 | 40.64 | 0.706 | **39.27** | 0.563 | +1.37 |
| **mean** | **41.30** | **0.666** | **40.06** | **0.558** | **+1.24** |

**All six gaps are positive.** Neither curve can be read on its own — §2
explains why — but a consistent sign across six matched checkpoints is the
strongest statement this design supports: **the term costs about 1.24° of error
and buys about 0.108 of turn ratio.**

**The control's final checkpoint reads 39.27°, 0.81° better than the trunk — and
that is a wander, not a gain.** §3.1 continues this arm to 6000 steps and finds
no trend: the 39.27 is the lowest of twelve checkpoints whose mean equals the
trunk's. An earlier version of this section quoted the 0.81° as a free gain, and
that was reading the last point as a level.

What does hold is the baseline correction: the honest cost of the term is **+1.37°
at the final step against the control**, not the +0.56° it looks like against the
trunk, because the control happened to be low at that step. The six-checkpoint
mean of +1.24° is the figure to quote, since it does not depend on where either
arm happened to be at step 3000.

Two incidental confirmations from the pairing:

- **Common-mode wander cancels.** At step 2000 both arms dip in turn ratio
  together (0.578 and 0.515) because they see the same episodes in the same
  order. That is the variance the gap column removes, and the reason the gap is
  readable where the raw curves are not.
- **The term is what moves the magnitude — probably.** Across these six
  checkpoints the control's turn ratio is flat to within 0.02 while the other
  arm's rises to 0.706. Over twelve checkpoints (§3.1) the control's own ratio
  drifts up by +0.008 per 1000 steps at t = +1.60 — the same direction, not
  distinguishable from wander. So "plain training recovers no magnitude at all"
  is **not established**; what is established is that the term moves it far more
  and far faster, which is enough for §3's conclusion.

### 3.1 The control continued to 6000 steps: the trunk is converged, not undertrained

The control's step-3000 reading of 39.27° looked like free improvement, so the arm
was continued another 3000 steps on the plain objective to see how much more was
there. Twelve checkpoints, step 500 to 6000, lr pinned at the 3e-5 floor
throughout (the schedule had already bottomed out before step 3000):

```
40.34  39.90  40.62  40.83  39.39  39.27
40.07  39.63  40.53  39.90  40.04  39.62
```

| | validation error | turn ratio |
|---|---|---|
| mean | **40.01°** (trunk 40.08°) | 0.572 (trunk 0.554) |
| sd across checkpoints | 0.49° | 0.032 |
| slope per 1000 steps | −0.082 ± 0.083, **t = −0.99** | +0.008 ± 0.005, **t = +1.60** |
| first 6 vs last 6 | −0.09° ± 0.58° | — |

**No trend distinguishable from wander in either column.** 6000 steps of plain
training nets 0.07°, against a per-checkpoint spread seven times that. The trunk
at step 24750 is not undertrained at this learning rate — it is converged into a
wander, and more steps are not a direction.

This is also the measurement that retires the 0.81°: it was the minimum of twelve
samples from a distribution whose mean is the trunk's own value.

**Method note, because this curve is genuinely misleading.** Over this session I
read a trend into three or four consecutive checkpoints four separate times and
was wrong each time — including once in a message that had just finished saying I
would stop doing it. The curve invites it: the validation set is fixed, so the
±0.5° swings are real movement in the model rather than sampling noise, which
makes them look like signal. What makes them unreadable is that batch size is 1
and gradients are clipped to norm 1.0, so each step is a unit step in the
direction of a single episode. The only reliable reads on this setup are a slope
with a standard error, or a paired arm at matched steps. `e54` does the former and
is cheap; §3 is the latter.

## 4. The granularity of the correction

`e52` puts the intermediate rungs on the ladder between §1's two extremes. Every
row is an oracle at its own granularity, so each is the ceiling for a predictor
of that shape, not a predictor:

| correction granularity | error | gain | share of the 11.62° |
|---|---|---|---|
| trunk, unmodified | 40.08° | — | — |
| one global scale (1.24×) | 39.35° | +0.73° | **6%** |
| **one scale per episode** | **30.33°** | **+9.75°** | **84%** |
| one constant angle per episode | 30.16° | +9.92° | **85%** |
| per-frame oracle angle | 28.46° | +11.62° | 100% |

(The global and per-frame rows reproduce §1's 39.36° and 28.46°, which is the
cross-check that the episode grouping is right.)

**84% of the available error is one scalar per episode.** The per-frame detail is
worth only the last 1.9°, so this is not a trajectory problem. And the reason a
global scale captures just 6% is the spread: the per-episode optimal scale has
median 1.10× but a 10th–90th range of **0.60× to 3.15×** — some episodes need
their turn cut by 40%, others tripled, and one factor cannot stand in for that.

The unexpected row is the fourth: a per-episode *constant* angle, held across
every frame, scores 85% — marginally better than rescaling the trunk's own
per-frame profile. The trunk's within-episode magnitude shape contributes nothing
recoverable.

So the target is a **single scalar per episode**, which is cross-episode
comparable in a way a pose is not, and E45 already showed a choice over canonical
candidates is learnable (top-1 59% against ~10% chance) from features in
comparable terms. This is the selection problem E16/E28/E31/E40 each closed, in a
form those probes never tried.

**The limit on all of this: 84% is a ceiling, not a gain.** Every row above is
chosen on the episodes it is scored on. What decides the direction is whether the
per-episode magnitude is *predictable*, and the 0.60–3.15× spread is what a
predictor has to resolve.

## 5. How much of it is reachable without new features (`e53`)

Fitted on 128 **train**-split episodes, scored on the same 64 validation
episodes, using only the magnitude the trunk already predicts for an episode.
Three predictors per target, of which `constant` ignores its input and is
therefore the control: a gain over the unmodified trunk means nothing unless it
beats that.

| target | correlation (held out) | best realised gain | of available |
|---|---|---|---|
| per-episode **constant angle** | **+0.665** | +0.41° | 4% |
| per-episode **scale** | **+0.178** | **+1.43°** | **14%** |

**The inversion is the finding.** Scaling realises 3.5× the gain from a
correlation a quarter the size, for two reasons that both matter:

- *Graceful degradation.* A wrong scale keeps the trunk's trajectory shape; a
  wrong constant angle discards it. The constant-angle control costs **−7.49°**,
  which is how expensive that shape is when the number is wrong.
- *The two targets ask different questions.* The oracle **angle** is essentially
  the episode's true turn, which the trunk's predicted turn tracks well (+0.665).
  The oracle **scale** is the ratio true/predicted — the trunk's own error — and
  the trunk's predicted magnitude barely predicts it (+0.178). That is one
  feature against one target, not a statement about everything the trunk
  represents; a different feature set may well carry it, which is what §6 points
  at. But it does mean a recalibration built on the trunk's own magnitude cannot
  get there.

This is also why §4's near-tie between the two oracles (85% vs 84%) was
misleading about what to build: oracles are interchangeable here, predictors are
not. A first version of `e53` measured only the angle target, found 4%, and would
have understated the direction by 3.5×.

### The 1.43°, decomposed honestly

The global level is not predictive skill, so it has to come out separately:

| | gain |
|---|---|
| global level alone (the `constant` predictor) | +0.71° |
| **episode-level signal, beyond that** | **+0.72°** |
| total realised — no new features, no training | **+1.43°** |
| still unreached, to the per-episode oracle | +8.67° |

The +0.71° reproduces §1's independently measured 0.72° global scale, which is
the check that these two probes agree.

**Caveat on the 1.43°:** 8 bins fitted on 128 episodes, scored on 64. A
legitimate held-out estimate, but the uncertainty at that sample size is real and
it should be refit on more episodes before being quoted as a deliverable.

**Why the "available" totals differ slightly between §4 and §5.** §4 reports the
per-episode scale oracle at 9.75° and §5 at 10.10°, on the same episodes and the
same checkpoint. The difference is the search grid: `e52` scanned scales over
0.6–3.2× and `e53` over 0.4–3.4×, and §4 itself shows why that matters — the
per-episode optimum reaches 3.15× at the 90th percentile, so the narrower grid
was clipping its own best answers. The wider figure is the better estimate of the
ceiling, and it moves nothing in either argument: the shares are 84% against 86%.
Both are quoted as measured rather than silently reconciled.

### 5.1 The gate: are the per-episode features predictable, and does it survive? (`e55`, `e56`)

§5 reached 14% of the ceiling from the trunk's own magnitude and §6 (as first
written) recommended building a regressor on E45-style per-episode features. That
recommendation was wrong, and this is the measurement that caught it — run before
anything was built.

Thirteen per-episode features, all from the model's own output plus input
geometry: predicted turn (mean/final/std), `spin_angle` and `spin_axis · normal`
at **the model's own predicted rest onset**, sweep norm, inertia eigenvalues,
elongation, radius, COM height, onset fraction. Fitted on 400 train episodes,
scored on 150 validation episodes. Three model families, so the result is not a
verdict on linearity, and `k` chosen by 5-fold CV on the train set:

| | held-out R² | realised gain |
|---|---|---|
| linear ridge (13 features) | +0.079 (in-sample +0.127) | +1.49° |
| quadratic + interactions (104 cols) | +0.045 | +1.76° |
| **40-nearest neighbours** | **+0.102** | **+1.98°** |
| best single global scale | — | +1.18° |
| per-episode oracle | 1.0 | +8.73° |

Margin over the (eval-fitted, therefore strong) global baseline: **+0.80°, 95%
paired-bootstrap interval +0.17 to +1.45**. Above zero — but the interval's low
end is inside the noise, and 23% of the ceiling is all that is reached.

**Two things kill it, and neither is the R².**

*The onset-dynamics features carry nothing about magnitude.* `spin_angle` +0.074,
`spin_dot_normal` −0.120, `sweep_norm` +0.088, `elongation` −0.022 — the four I
expected most from are at zero. The best features are the trunk's own turn
(+0.241) and `radius` (−0.232). E45's onset dynamics help *face selection*; they
do not transfer to magnitude, and the in-sample R² of 0.127 says this is missing
signal, not missing model capacity.

*The correction damages what was already right* (`e56`, the §9.1 check):

| | mean gain | median gain | worsened |
|---|---|---|---|
| global scale, all 150 | +1.18° | **+0.21°** | 49% (31% by >1°) |
| knn40, all 150 | +1.98° | **+0.32°** | 47% (31% by >1°) |
| **knn40, trunk already within 15° (50 eps)** | **−2.11°** | **−0.86°** | **78%** |
| knn40, the rest (100 eps) | +4.02° | +2.76° | 31% |

A +1.98° mean with a +0.32° median, carried by large fixes to badly wrong
episodes (95th percentile +21.06°, worst −24.44°), that makes 78% of the
already-good episodes worse. Structurally identical to the stable-face readout's
§9.1, from an unrelated mechanism: **scaling an angle that is already correct can
only move it away**, and nothing in the features says which those are — that is
precisely the self-error signal §5 measured the trunk as lacking (+0.178).

**This also explains §2 and §3 in reverse.** The loss term pushed *every* episode
to turn further, the correct ones included. That is why it cost 1.24° against its
control instead of gaining, and no weight could have fixed it.

### 5.2 Why it failed: the input does not determine the outcome (`e57`)

Run on the **complete dataset** — all 4137 train and 208 validation rigid
episodes — and it answers §6's open question directly.

### A. Nearly identical inputs give different outcomes

`episode_id` is `uid__environment__panel_rollout`, so 8 rollouts share an object
*and* a boundary configuration and differ only in initial conditions: geometry is
held exactly fixed for free. 15 186 rollout pairs from 544 groups, each pair
scored by input distance (initial velocity, the angular velocity implied by
x0 → x1, COM height, initial tilt — all standardised) against outcome distance:

| closest pairs | max input distance | turn difference | final-pose geodesic | vs unrelated |
|---|---|---|---|---|
| 0.2% (30 pairs) | 0.089 | 11.7° | **33.6°** | **37%** |
| 0.5% (75) | 0.134 | 15.5° | 39.6° | 44% |
| 1.0% (151) | 0.187 | 23.9° | 48.1° | 53% |
| 5.0% (759) | 0.421 | 25.6° | 52.6° | 58% |
| **two unrelated episodes** | — | 58.7° | **90.4°** | 100% |

The trend across all eight quantile bins is monotone (55° → 112° as inputs
separate), so the input genuinely carries information. But the limit is the
finding: **as input distance → 0 the outcome difference flattens at ~34°, not at
0.** Knowing the input narrows the outcome from 90° to 34°; it does not determine
it.

### B. The trunk already extracts essentially all of the available signal

Predicting the **true** total turn on the 208 validation episodes, fitted on all
4137 train episodes:

| predictor | R² | mean abs. error |
|---|---|---|
| train mean (no information) | 0.000 | 43.5° |
| **13 hand-made input features, kNN** | **0.446** | 28.9° |
| **trunk's own predicted turn, calibrated** | **0.419** | 30.7° |

The trunk is given the full point clouds and DINO features and extracts **no more
than 13 hand-made scalars**. Its raw turn is 29.2° against the truth's 62.2° —
the shrinkage — but calibrated away, the information content is the same.

### What this explains

The oracle scale is θ_true / θ_pred, i.e. **the trunk's own residual**. Chain the
two halves:

1. the true turn is ~44% predictable from the input (§B, two independent routes
   agreeing);
2. the trunk extracts essentially all of that;
3. so its residual is the irreducible ~56%;
4. so no feature-based correction can recover it — and `e55` measured exactly
   that, R² 0.10 for the scale against 0.42–0.45 for the turn itself;
5. so the shrinkage is the **error-optimal response to irreducible uncertainty**,
   not a defect. Which is why `e56` found the correction damaging the episodes the
   trunk got right: those are the ones where the outcome *was* determined.

**An approximate floor.** A predictor seeing an input emits one pose, so its error
is the spread of that input's outcome distribution. Pairwise 33.6° implies a
single-prediction error of roughly **24°** (via E|X−Y| ≈ √2·E|X−μ|, which holds
for a concentrated distribution and is approximate on SO(3)). Against the trunk's
40.08°. And three unrelated routes now put the floor in the same band: this
~24–34°, T8's held-out heading at 26.79°, and E45's 31.03° remaining under perfect
tilt.

**The honest caveat.** These input features carry initial *tilt* but not full
initial orientation, so a pair called "nearly identical" could still differ in
azimuth — which would make §A overstate irreducibility. §B is the reason I do not
think that is the explanation: the trunk has the complete clouds, hence complete
orientation, and gains nothing over 13 scalars. If anything beats both, this
conclusion needs revisiting.

## 6. What this closes, and where the problem actually is

**Closed: a weight sweep of this term.** I proposed one when the arm first looked
expensive, and §1 retires it — a sweep explores uniform strength, and the best
uniform strength is worth 0.72° even chosen with oracle hindsight. No weight
reaches the 11.62°.

**NOT closed, and this was a reasoning error: the conditional-mean objection to
§1.1.** An earlier version of this section claimed `e51`'s oracle row refuted it.
It does not. The oracle uses the **truth**, so it establishes that 11.62° of the
error is *attributable* to magnitude — an error decomposition — and says nothing
about whether magnitude is *predictable*. "The error lives here" and "the error is
reducible" are different claims and I conflated them.

The objection itself: conditional-mean shrinkage is what an error-optimal
predictor does when the outcome is genuinely uncertain, because under a geodesic
loss the conditional mean minimises expected error *by* being less dramatic than
any individual outcome. That is compatible with every number in this document,
and after §5.1 it is the **best single explanation for all four failures**:

- a converged conditional-mean estimator's residual is, by construction, not
  predictable from the information it already used — and 11 of my 13 features are
  derived from the trunk's own output or from its input geometry (`e55`);
- which is why the correction damages the episodes the trunk got right (`e56`): a
  calibrated estimator is correct where the outcome is determined, and a uniform
  push can only move those away;
- and why the gain appears only on badly-wrong episodes: those are where the
  outcome was not determined, the trunk hedged to the mean, and scaling up
  sometimes lands closer by luck.

`e57` (§5.2) then tested this on the complete dataset and **confirmed it
quantitatively**: the true turn is ~44% predictable from the input, the trunk
already extracts all of that, and nearly identical inputs still produce final
poses ~34° apart. The 11.62° is real and largely **unreachable in principle**,
because it requires information the input does not contain.

**Closed: this term, in this form, as a route to the gain.** §3 measured it
costing 1.24° against its paired control, and §4 says why that was the likely
outcome: the recoverable error lives in *which* episode turns how far, while a
loss that rewards matching magnitude frame by frame is satisfied just as well by
turning everything further. That is what the arm did — it reached a 1.27×
uniform-equivalent — and §1 caps uniform correction at 0.72°. The term had no
reason to prefer the conditional solution over the uniform one, and took the
uniform one.

**Closed: per-episode magnitude as a scalar regression, which is the direction
this document recommended before `e55` was run.** §5.1 measured it: 23% of the
ceiling, a +0.80° margin whose interval reaches down to +0.17°, and a correction
that makes 78% of the already-correct episodes worse. The recommendation was mine
and the gate that retired it was cheap — 15 minutes of forward passes against the
few hours the build would have taken.

**What the 8.73° actually requires.** Not a better magnitude predictor — a way to
know *which episodes the trunk got wrong*. Every route tried reduces to that:
the loss term lacked it (so it pushed everything), the global scale lacks it (49%
worsened), the feature regression lacks it (R² 0.10, 78% of good episodes
damaged), and §5 measured the trunk itself not having it (+0.178 against its own
error ratio). That is a confidence-estimation problem, not a magnitude problem,
and nothing in this plan addresses it.

**What is left of the 40°.** With magnitude closed, the residual is the
**axis/heading error: 31.50°** at oracle magnitude on these 150 episodes (28.46°
on the 64-episode set in §1). T8 measured held-out heading at 26.79° and E45
showed perfect tilt still leaves 31.03°, essentially all heading.

**And §5.2 raises a question larger than this plan: how much of that is a floor?**
Nearly identical inputs give final poses ~34° apart, implying a single-prediction
error floor near **24°**. T8's 26.79° and E45's 31.03° sit in the same band. Four
estimates from unrelated routes now cluster at ~24–31° against a current 40.08°,
which would mean roughly **9–16° is addressable and the rest is not**.

That should be measured properly rather than inferred from this probe, because it
changes what success means for the project. The clean version: for groups of
episodes with near-identical inputs, compute the error of the best single pose
prediction directly, instead of converting a pairwise distance. `e57` already
isolates the groups; it needs ≥3 members per tight group, so it wants the full
pool and a tighter input metric including full initial orientation.

**Also available, and nearly free: the 1.25× calibration.** One scalar on the
frozen trunk, −0.72°, no training. Small, and an inference-time patch of the kind
§9 of the stable-face doc warns about — but unlike that substitution this is a
one-parameter calibration that changes no axis and introduces no seam. Worth
having on the record; not worth calling a result.

## 7. Reproduction

```
# the ceiling, and the global-scale curve
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e51_magnitude_ceiling \
  --episodes 64            # -> runs/plan_v3/e51_magnitude_ceiling.json

# the step-0 reference both arms start from
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e50_step0_reference
                           # -> runs/plan_v3/step0_reference.json

# the paired arms (seeded from runs/plan_v3/seed_armA.pt at step 0)
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e15_mixture_head \
  --dataset new_datasets --manifest data/manifests/rigid_multiboundary_v3.json \
  --config experiments/rotation_rigid_prior_twopass_v1/config.json \
  --device mps --seed 42 --heads 1 --episodes 4137 \
  --passes-per-episode 1 --max-steps 3000 --validation-episodes 64 \
  --curve-episodes 64 --check-every 500 --save-every 250 --cache stream \
  --lr 3.125e-05 --output runs/plan_v3/results_mag8h.json \
  --magnitude-weight 8 --magnitude-form huber
# ... and again with --magnitude-weight 0 --output runs/plan_v3/results_base.json

# the control continued to 6000 steps (resumes the weight-0 checkpoint in place;
# --passes-per-episode 2 is needed, since steps = min(passes * episodes, max-steps)
# and 1 pass would cap at 4137)
#   ... --passes-per-episode 2 --max-steps 6000 \
#       --output runs/plan_v3/results_base_6000.json --magnitude-weight 0

# is an arm trending, or wandering? (reads the logs, costs nothing)
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e54_control_drift
                           # -> runs/plan_v3/control_drift.json

# THE GATE: are per-episode features predictable? (~15 min, no training)
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e55_scale_regression \
  --fit-episodes 400 --episodes 150
                           # -> runs/plan_v3/e55_scale_regression.json

# the distribution behind the mean (reads e55's cache, instant)
PYTHONPATH=src:. python \
  experiments/rotation_rigid_prior_twopass_v1/probes/e56_scale_distribution.py

# WHY it failed: does the input determine the outcome? (complete dataset, ~25 min)
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e57_outcome_determinacy
                           # -> runs/plan_v3/e57_determinacy.json
# --trunk off skips Part B's control and the forward passes
# --train-limit N for a quick pass; 0 (the default) is all 4137 train episodes
```

`e55`'s output caches every episode's features, oracle scale and full 151-point
error curve, so another model, another gating rule or another bootstrap can be
tried against the same data with no forward passes — `e56` is exactly that.

The sealed test split was not touched. `--magnitude-form squared` reproduces the
badly conditioned original; see `E49_SURVIVAL_SKEW_V1.md` §4 for why it is not
the default.
