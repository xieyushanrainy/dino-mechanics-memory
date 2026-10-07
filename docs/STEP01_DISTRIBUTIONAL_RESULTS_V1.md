# Steps 0–2 of the distributional plan — results

Run overnight 2026-10-07, against `EXECUTION_PLAN_DISTRIBUTIONAL_V1.md`. Sealed test
untouched. Steps run in the planned order 0 → 2 → 1, so the metric and the gate
existed before the training arms.

---

## Step 0 — the motion-plausibility metric (`e60`)

**It passes its acceptance test, and it fails the shipped pipeline.**

The acceptance test is synthetic because the artefact's data was never exported:
both directories named `stable_face_*` record their pipeline as
`non-penetration + seated descent + noise-kick`, which is the seated-descent
pipeline, not the stable-face readout. So the test injects the defect instead —
83° of rotation over 5 frames before rest onset, then one pose held to the end,
which is the readout's construction with §9.3's magnitude.

| check | result |
|---|---|
| injected artefact raises `spike` | **83%** |
| injected artefact raises `frozen` | **92%** |
| untouched ground truth raises `spike` | **0%** |
| untouched ground truth raises `frozen` | **0%** |

Over 12 exported rollouts, scoring the arms that do exist:

| arm | max step | spike | drift | penetration | **frozen** | **restless** |
|---|---|---|---|---|---|---|
| trunk baseline | 7.35° | 8% | 0% | 0% | 25% | **33%** |
| seated descent (**shipped**) | 8.52° | 17% | 0% | 0% | **83%** | 0% |

**Seated descent freezes 83% of rollouts.** Ground truth retains 0.02–0.44°/frame of
micro-motion after coming to rest; the shipped pipeline gives 0.00–0.01. The trunk
fails in the opposite direction, restless on 33%. Neither was visible to any pose
metric, which is the entire argument for having this one.

### Two things the acceptance test caught in the metric itself

Both would have shipped silently, and both are recorded in the probe.

**The spike check must be time-localised.** A first version compared global maxima
and detected nothing, because ground truth's own per-frame step reaches **4–17°** at
the bounces. A global comparison cannot see a large rotation injected *late*, where
the real motion has gone quiet — which is precisely the artefact.

**±4 frames was still too wide.** At that window the detector missed **42%** of
injected artefacts, because a real bounce four frames away was large enough to
excuse a 16°/frame spike at a quiet frame. ±1 absorbs timing slop without reaching
the nearest bounce, and guarantees ground truth cannot flag itself (the window
includes the frame itself, so its own ratio is at most 1).

---

## Step 2 — the calibration check (`e61`)

**The mixture hedges uniformly.** Per validation episode: claimed spread is the mean
pairwise geodesic between its K hypotheses; intrinsic difficulty is the dispersion
of the **true** outcomes of its 15 nearest neighbours in input space, over the
complete 4137-episode train pool.

| difficulty quartile | intrinsic | claimed spread |
|---|---|---|
| Q1 (easiest) | 64.7° | **54.0°** |
| Q2 | 80.2° | 47.2° |
| Q3 | 87.2° | 44.5° |
| Q4 (hardest) | 92.4° | **44.8°** |

**Spearman −0.131, Pearson −0.125.** At n=208 the standard error near zero is
~0.069, so this rules out a *positive* relationship and is **not** enough to claim
anti-calibration. The honest statement: the claimed spread is flat at 44–54° and
does not track knowability. The gate fires.

That is mechanistically what relaxed WTA should produce. Its loss is `min over k`,
which is **monotone in width** — nothing in it rewards being narrow where the
outcome is determined.

**Do not read the ratio.** Even over the full pool in 22 standardised dimensions,
the 15 nearest neighbours' outcomes disperse by 65–92° against the **33.6°** `e57`
measured for genuinely close pairs, so the absolute level is inflated by an unknown
factor. Only the ordering survives, which is all the correlation needs.

**Checkpoint caveat.** The mixture scored here is v2-era with 200 training episodes.
Its heads did separate (41.09°), so the test is meaningful, but it should be re-run
on step 1's arms.

---

## Step 1 — WTA against NLL, frozen trunk

400 episodes, K=5, 3200 steps, trunk frozen and loaded from arm A (149 tensors; the
K=5 head starts at initialisation; 36,770 of 1,326,570 parameters trainable). Both
arms share that start exactly, so the pairing holds.

### The guard first: neither arm collapsed

| arm | K | spread | steps | status |
|---|---|---|---|---|
| wta | 5 | 37.86° | 3200 | ok |
| nll | 5 | **52.80°** | 3200 | ok |

**This refutes the failure mode I predicted.** The Voronoi kernel truncates each
hypothesis to its own cell via `amin(1)`, so only the nearest receives gradient —
hard WTA with no epsilon keeping losers alive — and `mixture_head`'s docstring says
that collapses. It did not. The heads separated **40% wider** than the control's.

The likely reason, and it is worth keeping: relaxed WTA's epsilon pulls *every* head
toward *every* truth, which is a centralising force. Pure truncation has no such
term, so losing heads drift freely instead of being dragged toward the consensus.
Removing epsilon changes the behaviour — just in the opposite direction.

### Error metrics: a wash

| arm | committed | best-of-K | fit | turn ratio | worst head |
|---|---|---|---|---|---|
| wta | 44.61° | **32.94°** | 48.00° | 0.477 | **70.74°** |
| nll | **44.18°** | 33.10° | 47.80° | 0.443 | **81.67°** |

Both reproduce the **mean-collapse signature** on a frozen trunk: the committed pose
(44.2–44.6°) is *worse* than arm A's single head at **40.08°**, while best-of-K is
far better at ~33°.

### The per-head profile is the tell

| arm | best → worst |
|---|---|
| wta | 32.9 · 42.6 · 49.6 · 57.1 · **70.7** |
| nll | 33.1 · 44.8 · 52.1 · 64.0 · **81.7** |

NLL's heads are uniformly worse except the best one. That is the "winning by
breadth" pattern the per-head guard exists to catch: it spread wider and bought the
same coverage with a worse tail.

### The gate: NLL at both bandwidths — **it passes**

All three models scored through the same probe, the same 208 validation episodes and
the same two bandwidths, one of which is not the NLL arm's training value:

| model | NLL @ bw20 | NLL @ bw25 | best-of-K | chordal | modes (of 5) | top-mode weight |
|---|---|---|---|---|---|---|
| hist N200 (WTA, full training) | 1.345 | 0.973 | 36.79° | 47.96° | 3.38 | 49.0% |
| wta arm (frozen trunk) | 1.273 | 0.927 | **34.05°** | 45.30° | 3.23 | 52.4% |
| **nll arm (frozen trunk)** | **0.909** | **0.694** | 34.22° | **45.16°** | **3.87** | **40.8%** |

**NLL training improves the honest metric at both bandwidths** — −0.364 at bw20 and
−0.233 at bw25 against its paired control. Same direction at both, so it is not an
artefact of scoring at its own training value, which is what the pre-registration
required.

Two supporting signs, both in the direction you want from a density rather than a
point predictor: the NLL arm resolves **3.87 of 5** distinct modes against the
control's 3.23, and its **top mode holds only 40.8%** of the weight against 52.4%.
It is less dominated by one hypothesis.

And best-of-K went 34.05 → 34.22, marginally **worse**. That is the pre-registered
"expected, not a failure" row: `min over k` is the control's own loss.

### A provenance gap in E22's numbers, which must not be read as a comparison

`E22` reports NLL **0.669** at K=5. That number is **not reproducible against any
checkpoint currently on disk.** Scoring the only K=5 checkpoint that exists
(`resume_K5_N200.pt`, step 4992) through the same probe gives 0.973, and **every**
other number differs too — best-of-K 36.79 against E22's 32.32, chordal 47.96
against 44.62. A difference that large across all metrics is a different *model*,
not a scoring discrepancy; it is not the episode count either, since 128 episodes
gives 0.920.

E22's saved JSON records `heads`, `episodes`, `bandwidth` and its results, but
**not which checkpoint produced them**, so the model cannot be identified. `e22` now
records the checkpoint path in its output so this cannot recur.

What this does and does not change:

- **Does not change the gate.** All three models above went through identical
  settings, so that comparison is internally valid.
- **Does invalidate one comparison I nearly made:** "the nll arm's 0.694 against
  E22's 0.669" is meaningless, because they are different models.
- **Does not affect E22's internal finding** that K=5 beats K=8 under NLL (0.669
  against 0.892) — that was one consistent run of its own.

---

## What these three steps establish

- There is now a metric that scores **motion** rather than poses, it is validated
  against a known defect, and the shipped pipeline fails it.
- The mixture's uncertainty is **not** calibrated — the spread is constant, which is
  exactly what its loss incentivises.
- Training on the honest metric does **not** collapse the heads, contrary to the
  predicted risk — it spreads them 40% wider — and it **improves the density at both
  bandwidths**, which is the gate. On error metrics it is a wash, and its per-head
  tail is worse, which is the price of the extra width.
- But it **does not fix calibration, and makes it worse**. Both arms are
  anti-calibrated; the density score and the honesty of the uncertainty are
  different things, and only the first responded to training.
- So step 1 passes its own gate while closing off the reason it was attractive. The
  next lever is a head that **predicts its own scale**, which is a smaller change
  than step 3 and was not in the plan.

## Step 2 again, on step 1's arms — and NLL training makes calibration *worse*

The natural follow-up, run on both arms with turn magnitude controlled:

| arm | Voronoi NLL @bw25 | raw correlation | **controlled** | verdict |
|---|---|---|---|---|
| wta | 0.927 | −0.166 | **−0.162** | anti-calibrated |
| **nll** | **0.694** (better) | −0.237 | **−0.246** (worse) | anti-calibrated |

**Both mixtures are anti-calibrated** — they claim *narrower* spread where the
outcome is *less* knowable, which is worse than being flat — and **the NLL arm is
the worse of the two**, at 3.6 standard errors against the control's 2.3 (n=208,
SE≈0.069).

So the better density and the worse calibration come together. **This falsifies the
assumption written into the plan and into this probe's own verdict text**, which both
said NLL training was the indicated fix for uniform hedging. It is not.

**The reason is structural, and it says what would work.** The Voronoi kernel's
bandwidth is a **global hyperparameter**, not something the model predicts. So the
model's only way to express "I am uncertain here" is to move its hypotheses apart —
and nothing in the loss asks it to do that *per episode*. NLL improves **where the
hypotheses sit**, not **how wide the claim is**. Calibration needs a model that
**predicts its own scale**: a per-episode bandwidth, or mixture weights that are free
to concentrate. Neither arm has one.

**The confound was checked and does not explain it.** Turn magnitude plausibly drives
both axes — a small-turn episode has an ill-conditioned axis, inflating its
neighbours' dispersion, while its own hypotheses sit near the identity, shrinking
their pairwise geodesic. Measured: turn drives the claimed spread (**+0.40 to
+0.48**) but has essentially **no effect on difficulty (−0.045)**. A confound needs
both legs, so the path is broken and the correlation barely moves when controlled.

## What to do next, and what not to

**Do not read the error columns as a result.** Both arms' committed pose (44.2–44.6°)
is worse than arm A's single head at 40.08°. A mixture does not give a better single
answer, which is what `K6` §8 said in advance and what E16/E17/E28 closed twice.

**The frozen trunk is a floor, not a ceiling.** These arms trained 36,770 of
1,326,570 parameters. A fine-tuned-trunk version is the obvious follow-up and belongs
on a lab GPU (~10–15 min/arm there against ~55 min locally).

## Reproduction

```
# step 0, with its acceptance test (local, ~20 min)
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e60_motion_plausibility \
  --acceptance

# step 2 (local, ~15 min; --fit-episodes 0 means the complete train pool)
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e61_calibration \
  --fit-episodes 0 --neighbours 15

# step 1, the paired arms (local, ~30 min each)
#   ... --heads 5 --episodes 400 --passes-per-episode 8 --max-steps 3200 \
#       --freeze-trunk on --trunk-checkpoint runs/plan_v3/seed_armA.pt \
#       --mixture-loss {wta|nll} --nll-bandwidth 20
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e62_step1_compare
```
