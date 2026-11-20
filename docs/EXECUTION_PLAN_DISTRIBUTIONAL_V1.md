# Execution plan — the distributional route, with a metric first

Written 2026-10-07, after `PLAN_V3_MAGNITUDE_TERM_RESULTS_V1.md` closed turn
magnitude on four routes. Four steps, in order, with the gate that stops each one.

> **Read this first.** Step 0 is a measurement tool, not a result. It exists because
> the stable-face readout's aggregate numbers looked like a win until someone
> rendered it, and the thing that would have caught it — a motion-plausibility
> metric — still does not exist. Build the ruler before the next thing that needs
> measuring.

---

## 0. Why this plan and not another

Three findings set it up, all on the complete dataset (4137 train / 208 validation):

- **Point prediction is near its ceiling.** Episodes with near-identical starting
  conditions end up **33.6°** apart (`e57`, closest 0.2% of 15 186 pairs). Handing a
  predictor the simulator's *own* impulse, application point, torque, mass, material
  and exact initial orientation moves R² on the turn magnitude from **0.443 to
  0.463** (`e58`). The implied single-prediction floor is ~24°, against a current
  40.08° — though see §5, that floor is disputed.
- **Multimodality is real and already demonstrated.** The K-way mixture beats a
  matched-spread hedging null by **+15.01°** on best-of-K, and the margin *grows*
  with K, which random hedging cannot produce (`K6`). On the main dataset the margin
  is **+27.72°** (`E15`).
- **But the honest metric has one measurement and zero optimisation passes.**
  `E22` scored the mixture's Voronoi-WTA NLL at **0.669 (K=5)** and **0.892 (K=8)** —
  reversing the best-of-K preference for larger K — and the project then moved on.
  Nothing has ever been *trained* against it.

So: the generator is not the bottleneck and the error-vs-GT metric is asking for
something the data does not contain. The plan is to make the honest metric the
target, and to build the missing plausibility ruler before anything else.

---

## 1. Step 0 — a motion-plausibility metric · **DONE**, see `STEP01_DISTRIBUTIONAL_RESULTS_V1.md`

**Why.** Every number in this project scores a *pose*. Nothing scores whether the
*motion* looks real. That is the gap the stable-face readout fell into: it injects
**83° of rotation where the true trajectory contains about 20°**, visible as a pause,
a 15.9°/frame lurch, then a freeze — and no aggregate number flagged it.

**What to compute**, per episode, from a predicted trajectory and the truth:

| component | why |
|---|---|
| per-frame rotation step, distribution vs GT's | GT stays under **1.1°/frame**; this alone catches the 15.9° spike |
| interpenetration with the boundary | from `boundary_point` / `boundary_normal`, already in the batch |
| energy monotonicity | COM height should not rise while settling |
| rest is absorbing | once stopped, stays stopped — reuse `e37_rest_onset`'s backwards scan |

**ACCEPTANCE TEST, and it is not optional.** Run it on the stable-face readout's
exported rollouts. **It must flag the 15.9°/frame spike.** If it does not, the metric
is wrong and must be fixed before it is used to judge anything else.

**Cost.** ~300 lines; 208 validation episodes with a forward pass ≈ **20 min**.
Local is fine.

**No gate** — this is infrastructure, it does not pass or fail.

---

## 2. Step 1 — train the mixture on NLL instead of relaxed WTA · **DONE, GATE PASSED**

**Why.** `voronoi_nll` already exists in `e22_mixture_density.py` and its body is
**fully differentiable** — `rotation_geodesic`, `amin`, arithmetic, no `detach`, no
numpy. It only returns `float(...)`, which kills the graph. Making it a loss is one
line. Then training and evaluation finally agree on what "good" means, which they
never have: relaxed WTA optimises `min over k`, which *is* the best-of-K metric, so
a good best-of-K score for a WTA model is partly a restatement of its own loss.

**Freeze the trunk.** This is the decision that sets the cost. A frozen trunk lets
the features be cached once and makes each arm minutes rather than hours, and it
isolates the variable: "does NLL training give a better density" never gets confounded
with "the trunk trained more".

**Arms.** WTA control vs NLL at matched K, then a sweep: K ∈ {3, 5, 8} × kernel
bandwidth. The sweep is affordable only because the trunk is frozen.

**GATE.** Does NLL-training improve NLL over WTA-training at matched K? Expect
best-of-K to *degrade* — that is the honest trade, not a failure, because best-of-K
rewards hedging and NLL does not. Report both. If NLL does not improve, the mixture
is already at its density ceiling and step 3 should be reconsidered.

**Cost — corrected after reading the architecture.** The feature cache is **not
feasible**: the head consumes per-point per-frame trunk features,
`[1, 59, 2048, hidden]` at ~62 MB per episode, so 4137 episodes would need **~256
GB**. `--freeze-trunk` still skips the backward pass (36,770 of 1,326,570 parameters
trainable) but the forward pass still runs. Measured shapes: **~25 min/arm** at 400
episodes, **~55 min/arm** at the full pool, roughly 4–6× faster on a lab GPU.

**A risk specific to this arm.** The Voronoi kernel truncates each hypothesis to its
own cell via `amin(1)`, so only the nearest hypothesis receives gradient — this is
effectively **hard** WTA, with no epsilon keeping losing heads alive.
`mixture_head`'s docstring records the consequence: one head wins everything and the
rest stay at initialisation. Read `mode_spread_degrees` before anything else; the
trainer already refuses to interpret a collapsed run.

### Pre-registered reading, written before the run

Recorded in advance because this session has misread loose curves more than once.

| observation | reading |
|---|---|
| either arm's `mode_spread_degrees` < 1° | **no comparison.** That arm never ran as a mixture. For the NLL arm this is the predicted failure above, and the fix is a *relaxed* density (a floor share of mass for every hypothesis), not a different bandwidth |
| NLL arm scores better on **Voronoi NLL** at *both* bandwidths 20 and 25 | **the gate passes.** Training on the honest metric improves it |
| NLL arm wins at bandwidth 20 only | **weak.** It won at its own training bandwidth; report as such, do not generalise |
| NLL arm scores worse on **best-of-K** | **expected, not a failure.** `min over k` is WTA's own loss, so WTA is trained directly on that metric |
| NLL arm scores worse on NLL too | **the gate fails.** The mixture is at its density ceiling and step 3 needs reconsidering |

Both arms must be scored at the **same** bandwidths, including one that is not the
NLL arm's training value, or the comparison is rigged.

---

## 3. Step 2 — the calibration check · **DONE** (on the old checkpoint; re-run on step 1's NLL arm)

**Why.** This is the only test that distinguishes "learned the distribution" from
"emitted a wide spread". Nobody has run it.

**What.** Take `e57`'s near-identical input pairs, whose true outcomes sit **33.6°**
apart. A calibrated model should report roughly that much spread *for those inputs*.

> **RESULT, 2026-10-07: both arms are ANTI-calibrated, and NLL training made it
> worse** (−0.246 against the WTA control's −0.162, turn magnitude controlled). The
> assumption below — that step 1 would fix uniform hedging — is **falsified**. The
> Voronoi bandwidth is a global constant, so the model cannot express per-episode
> uncertainty at all; the next lever is a head that predicts its own scale. See
> `STEP01_DISTRIBUTIONAL_RESULTS_V1.md`.

**GATE.** Claimed spread within ~1.5× of measured → calibrated enough to proceed.
Much wider → the model is hedging and best-of-K flattered it. Much narrower → it is
overconfident and NLL will punish it on held-out data.

**Cost.** ~200 lines reusing `e57`'s pair machinery; ≈ **20 min**. Local.

---

## 4. Step 3 — a hull-face prior, as a prior and not a post-process

**Depends on 0–2.** Without the motion metric and the calibration check there is no
way to tell whether this worked or merely moved the problem.

**The idea.** The machinery that enumerates the exact statically-stable orientations
(median **10** per object) was used to *correct a finished prediction*, which is
precisely where the 83° injection came from. Use it instead to define where the
resting-pose distribution lives: the model predicts **which face**, plus **how far off
it**.

**Use the 8.82° measurement.** Real resting poses sit **8.82° off** their nearest hull
face on average, not 0°. So the tilt distribution centres near 8.82°, not at zero.
This is what addresses the caveat that undercuts the "0% impossible poses" headline:
scored with `frame_margin` and carrying the *model's own* predicted centre of mass,
the **oracle face measures 47.9% unstable against ground truth's 7.9%** — because
pinning an orientation exactly onto a face while the centre of mass comes from
elsewhere is not what a settled object looks like.

**THE DESIGN DECISION, which needs a human call:**

| | discrete face × continuous tilt | full-trajectory generative |
|---|---|---|
| scope | small — a head on the frozen trunk | large — new architecture |
| fixes the resting pose | yes | yes |
| fixes the **path** (the 83°) | **no** — still an endpoint | **yes, by construction** — every sample is a whole motion from a model trained on real motions |
| cost | hours | days, lab GPU |

The second column is the one that makes the path problem and the distribution problem
a single problem. That is the argument for paying for it, and it is why this decision
should not be made by default.

**Cost.** Days, lab GPU. Not a session-sized task.

---

## 5. Do not do these — each is measured, not assumed

| | evidence |
|---|---|
| **A stability penalty in the loss** | six configurations learned **0.8–1.8°** of ~58° available. Structural: escaping a balanced pose needs a large rotation *through* worse-scoring poses, and gradient descent will not take the first step |
| **Differentiating through the settling** (stage 2) | **null** — 12 matched checkpoints never >0.70° apart. Note both explanations ever offered for this null have been withdrawn, so a weight sweep is *not* ruled out; what is ruled out is expecting it to work for the stated reason |
| **A turn-magnitude loss term** | **+1.24°** against its paired control, 6/6 matched checkpoints the same sign |
| **More plain training** | 12 checkpoints, step 500–6000: mean 40.01 against the trunk's 40.08, slope −0.08 ± 0.08°/1000, t = −0.99 |
| **Building diffusion to lower error-vs-GT** | `K6` §8: it gives a better *distribution*, not a better *single* prediction, because selection is upstream and independently closed twice (E16 0.96× chance; E17 no collapse rule beat the single head; E28 beat chance but lost to averaging) |

**Plausibility is not a thing to ask a gradient for.** Build it into the output space
(step 3) or filter for it at inference — sample 20, drop the ones that fail
`frame_margin`, report the rate. That option only exists for a sampler: you cannot
reject your only answer.

---

## 6. A separate lever, untested, possibly the largest

**Let the model observe past the first bounce.** It currently sees two frames. `e59`
measured where the information goes:

| horizon | initial spin axis → true rotation axis | turned so far |
|---|---|---|
| frame 5 | **14.1°** | 41.3° |
| frame 15 | **57.5°** | 63.5° |
| frame 30 | 58.7° | 76.1° |
| final | 61.7° | 77.8° |

Between frames 5 and 15 the object turns only 22° more and the prediction collapses.
That interval is the first bounce: **free flight is predictable, contact destroys it.**
An input window reaching past it should leave a far more predictable remainder.

Two caveats. It **changes the task** — there is less left to predict — so the numbers
are not comparable to anything historical, and that must be stated wherever they are
reported. And it depends on whether the downstream use can afford to observe longer.

This is the only identified lever that could reduce the *irreducible* part rather
than working around it, and it has never been tried.

---

## 7. What would invalidate this plan

- **The floor is disputed by 2×.** Stage A measured **16.95°** pairwise on v2 (126
  near-identical pairs); `e57` measured **33.6°** on complete v3 (closest 30 of
  15 186). Those imply single-prediction floors near 12° and 24°. If the truth is
  nearer 12°, materially more of the 40.08° is addressable and point prediction is
  less capped than §0 assumes. **Measuring this properly is the highest-value open
  item** — directly, as the error of the best single pose for a group of
  near-identical starts, not converted from a pairwise distance.
- **Anything beating R² 0.46 on the turn magnitude** would reopen the irreducibility
  reading. `e58` caches every episode's features and targets, so a new model can be
  fitted against the same data with no forward passes.

---

## 8. Order of work, and where to run it

| step | where | wall clock |
|---|---|---|
| 0 · motion metric | local | ~1.5 h including compute |
| 2 · calibration | local | ~1 h |
| 1 · NLL mixture, frozen trunk | local, cache unattended | ~2 h cache, then minutes per arm |
| 1b · fine-tuned trunk, if warranted | **lab** | ~40 min/arm on GPU |
| 3 · generative head | **lab** | days |

Recommended sequence **0 → 2 → 1 → (decide) → 3**. Step 0 first because it is the
cheapest and it is the acceptance tool for everything after it.

The sealed test split stays sealed throughout.
