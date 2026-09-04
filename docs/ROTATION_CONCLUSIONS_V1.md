# Rotation in PhysTrace: why it is not solvable in the current architecture

## Material passport

- Recorded: 2026-08-31
- Scope: the shared physical trunk and the rigid contact correction head
- Purpose: state the argument and the evidence behind it, in one place
- Evidence: nine probes and three trained runs, 2026-08-29 to 2026-08-31
- Split: validation only. **Sealed test never opened.**
- Deployed `src/`, `scripts/`, `config/`, manifests, checkpoints: unmodified
- Detailed measurements: `ROTATION_BOTTLENECK_PROBE_RESULTS_V1.md`
- Prior analyses this supersedes in part: `ROTATION_FAILURE_DIAGNOSIS_V1.md`,
  `ROTATION_ESSENTIAL_PROBLEMS_AND_TEST_PLAN.md`

This document is the argument. The companion results document is the notebook:
chronological, with every caveat and every number. Where the two differ, the
results document is authoritative on measurements and this one on reasoning.

---

## Executive summary

Rotation is not solvable in either the physical trunk or the rigid correction
head, and the two failures share one cause.

> **AMENDED 2026-09-03 by probes E8-E13 — read sections 8 and 9 before acting
> on this document.** The bottleneck is now identified as **generalisation**:
> the model memorises its ~99 rigid training objects and validation is pinned at
> 43-45 deg regardless of fitting, capacity, objective or training length. The claim that the trunk is near the *achievable* ceiling was
> too strong. E6 bounded a narrow predictor family, not the information. E8
> measures the information directly and finds roughly three quarters of the
> post-contact error is **not** explained by unpredictability.

**The trunk does not extract the available rotation information.** Handed a
perfect oracle built from the observed spin — the exact contact frame plus the
free pre-contact spin — the best achievable error is `43.7` degrees against the
trained model's `44.6`, so within that predictor family the model is at the
limit. But near-identical launches of the same object diverge by only `18.6`
degrees post-contact (E8), against a model post-contact error of `46.8`. The
target is far more determined by the observation than the model's behaviour
implies. Its hedging is still the correct response to *its own* uncertainty; the
uncertainty is larger than the task requires.

**The correction head did not repair the resting pose.** Given 85% of the
training gradient its correction grew **6.5% in 92 epochs** and the target metric
got worse. An earlier version of this document attributed that to the layer
being gated off at rest; that was **measured and found false** (contact strength
is 0.645 at rest vs 0.683 at impact). The failure is now attributed to two
measured objective bugs plus a possible optimisation barrier — see results
section 13.2.

**The shared cause:** contact is where rotation is decided, and neither
component models contact as a process. The trunk treats it as something to
predict through; the head treats it as an instant to correct at.

---

## 1. The system, in one paragraph

The model observes **two point clouds** and predicts **59 future frames** of 3D
point positions. Position is easy — it is a ballistic arc and the COM terms
handle it. Orientation is the problem. The object flies, strikes a floor or box
wall, tumbles, and settles. Ground-truth contact occurs on average at **frame
14.6 of 59**, so roughly a quarter of the horizon is flight and three quarters
is post-impact.

Two components could get orientation right, and this document takes each in
turn:

1. the **shared physical trunk**, which predicts orientation from the
   observation;
2. the **rigid contact correction head**, which could adjust orientation at
   contact.

---

## 2. Part one: the physical trunk

### 2.1 Flight is predictable, and the signal is sitting unused

The rotation between the two *input* frames gives the spin rate directly. Simply
continuing that spin predicts the first future frame to **1.1 degrees**. The
trained model scores **18.8 degrees** on the same frame — worse than predicting
no rotation at all (8.3 degrees).

So there is a free, parameter-free quantity, already computed inside the model,
that is **17x more accurate** at short range than the trained network, and the
network's output ignores it.

Averaged over all pre-contact frames the gap is `4.2` degrees for the free spin
against `16.8` for the model. This is real and it is unexploited.

### 2.2 Post-impact is not predictable, and this was tested directly

The obvious hypothesis is that the model fails because it cannot tell *when*
contact happens — keep spinning too long and you are catastrophically wrong, so
it plays safe. That hypothesis is wrong, and testing it is the pivot of the
whole investigation.

We built predictors handed the **ground-truth contact frame** — information no
model could ever have (E6):

| predictor | rigid error |
|---|---:|
| predict no rotation at all | 55.4 |
| spin freely for the whole horizon | 84.6 |
| **spin until the true contact frame, then hold** | **45.6** |
| trained model | **44.6** |
| **free spin while airborne, then hand over to the trained model at the true contact frame** | **43.7** |

Two things follow.

**Contact timing is not the missing information.** Given the exact contact
frame, the spin-then-hold predictor scores `45.6` — *worse* than the trained
model.

**The ceiling on this entire direction is 0.9 degrees.** The best oracle
combination reaches `43.7` against the model's `44.6`. That is an upper bound,
and it requires information that does not exist at inference.

Split by phase, the reason is plain:

| phase | predict nothing | trained model | best oracle |
|---|---:|---:|---:|
| airborne | 22.3 | 16.8 | **4.2** |
| after impact | 57.8 | **46.8** | 48.7 |

Airborne, the free spin is 4x better than the model. After impact, everything
lands between 47 and 58 degrees and nothing beats the trained model. Since
post-impact is ~75% of the horizon, capturing the entire airborne win is worth
`0.9` degrees overall.

### 2.3 Why the model hedges, and why that is correct

Impacts amplify small differences. Which corner strikes first, at what angle,
over what contact patch — these decide the outcome and are not recoverable from
two frames taken before the impact.

When a model must emit **one** answer and the truth could be many things, the
answer minimising average error is the middle of the distribution. For rotation
that means barely rotating. The model predicts a nearly horizon-independent
`~30` degrees of rotation regardless of whether the truth is `8` degrees (frame
1) or `62` degrees (frame 59).

This is not timidity to be trained out. It is the optimal response to genuine
uncertainty under a single-answer loss.

Supporting measurement (E1b): the target's angular speed runs **8.0 down to 0.6
degrees per frame** — fast tumbling, then contact damping. The model emits a
flat **0.4 to 1.0** across the whole horizon. It has no free-flight phase and no
settling phase because it has committed to an average.

### 2.4 Two attempts to force it to rotate, and what they revealed

**Attempt one (E4) — hardwire the spin into the output.** Compose the learned
rotation on top of the integrated observed spin, so the model starts from the
physically correct trajectory and only learns a correction.

Result: **worse**, `66.3` against a control's `48.4`. By frame 59 the fixed spin
has accumulated roughly 470 degrees, and cancelling that is a harder regression
than predicting orientation from scratch. Handing a network a divergent
trajectory to subtract does not help it.

**Attempt two (E5) — give the network a dial.** Predict a per-frame angular
velocity, integrate it, and let a learned gate damp it where the model expects
contact. Zero-initialised so it *starts* at free flight and only has to learn
when to slow down. The boundary graph was also made pose-consistent.

Result: statistically identical to the control (`48.07` vs `48.40`). And the
gate collapsed:

```text
epoch   gate   predicted step speed   error
    1   0.879           4.16          68.31
   10   0.202           0.96          51.03     <- collapse
  131   0.116           0.49          48.07
```

By convergence the damping gate reads `0.002` and predicted angular speed is
`0.49` against a target of `4.14` — indistinguishable from the control's `0.51`.

**This is the most informative single result about the trunk.** The model was
handed control of the angular velocity and chose to switch it off. Not "failed
to learn it" — was given it, and rejected it, because using it made the average
error worse. That is the model reporting the same conclusion the oracle test
reached independently.

### 2.5 What was ruled out along the way

Before concluding "unpredictable", the cheaper explanations were tested and
eliminated:

- **Not capacity or expressiveness.** The unmodified model fits a single hard
  episode (163.7 degrees of rotation) down to **1.86 degrees** (E3). It can
  represent and optimise large, horizon-varying rotation perfectly well.
- **Not the loss metric.** Switching geodesic to chordal moved the result by
  `0.12` degrees (E4), despite the gradient reallocation being real and large
  (E2: geodesic gives 65% of its gradient to frames already within 15 degrees).
- **Not the cohort mixture.** A rigid/soft family weight moved it `0.29`
  degrees (E4).
- **Not training duration.** Rotation converged by epoch ~30 of 209; epochs
  30-209 bought `2.4` degrees.
- **Not the Kabsch head or the SVD backward.** `final_kabsch.motion` is the
  fifth largest gradient in the model (E2).

### 2.6 Trunk conclusion (amended)

```text
predict nothing              55.4
trained model                44.6
best oracle in the omega family  43.7   <- the model is at THIS limit
```

Within the observed-omega predictor family, with oracle contact timing, the
model is at the limit. **That is not the same as the achievable ceiling**, and
section 8 records why: E8 shows the observation determines the outcome far
better than any member of that family achieves.

---

## 3. Part two: the rigid correction head

A different question. Forget predicting the full trajectory — can the object at
least **come to rest plausibly**, instead of balancing on a corner?

### 3.1 Three locks, discovered in order

**Lock one: the head's angular path was never trained.** The deployed expert is
trained linear-only. Verified in the checkpoint itself:

```text
axis_angle.weight  absmax = 0.000e+00
axis_angle.bias    absmax = 0.000e+00
```

so its rotation correction is identically zero and `R_expert == R_global`.

**Lock two: the router discards the expert's rotation.**
`material_routed_contact.py:116` returns `rotation=global_output.rotation`
unconditionally, while routing `position` and `com` per object. Inert today
because of lock one; a correctness bug the moment lock one is removed, since the
expert builds its `position` from its *own* rotation.

**Lock three: the non-penetration safeguard is a pure translation.** It measures
penetration depth and slides the whole body outward. It never rotates anything.

The consequence: the trunk emits an orientation, nothing downstream can change
it, and the safeguard lifts the body clear of the plane at that orientation —
leaving it parked on whichever vertex happens to be lowest. That is exactly the
reported symptom.

### 3.2 The symptom, measured

Nothing in the repository had ever measured it. Adding a support-polygon metric
(E7) gives, for the deployed system:

```text
support margin            1.75      (>1 means COM outside the contact footprint)
unstable rest fraction    0.4667    (47% of resting frames)
```

**On 47% of resting frames the centre of mass projects outside the contact
footprint.** The body is in a pose it could not physically hold.

### 3.3 What settling actually requires

A box landing on a corner does not settle by being nudged. It **topples**: it
pivots about the contact edge, rotating steadily over many frames, until its
centre of mass passes inside its footprint and friction brings it to rest.

That is sustained rotation *after* contact, driven by torque about a moving
contact edge. It is a process with duration.

### 3.4 The experiment and its result

We removed locks one and two: unfroze the angular modules, resumed from the
selected linear checkpoint with the linear path frozen (verified bit-identical
after training, so any regression is attributable to rotation alone), added the
missing static-stability objective, and wrote a router that routes rotation with
position and com and asserts the three agree.

Result — **failed its primary gate**:

| metric | linear-only | angular |
|---|---:|---:|
| **unstable rest fraction** | 0.4667 | **0.4791** |
| false floating | 0.0336 | 0.0345 |
| rest angular speed | 0.5029 | 0.5597 |
| rotation | 48.2145 | 48.0983 |

Two causes were defects in the experiment and are correctable: the stability
weight was mis-scaled (it became 85% of the objective), and the squared-hinge
surrogate optimises a mean while the gate counts a threshold, so the two
diverged.

The third cause is structural and is the finding:

```text
correction magnitude   epoch 1: 0.02227    epoch 92: 0.02371    (+6.5%)
support gap            unchanged throughout
```

**Even with 85% of the gradient budget aimed at stability, the head's correction
grew 6.5% over 92 epochs.** Capacity is not the limit — `max_angle` is 90
degrees. The limit is that the correction is multiplied by contact strength,
which is near zero outside a narrow window around impact.

### 3.5 Head conclusion

A momentary nudge inside the impact window cannot relocate a resting body's
centre of mass over its support polygon, and the safeguard beneath it can only
translate. The head has capacity without leverage. Removing the router lock
revealed that the component underneath it has no authority either.

---

## 4. The unifying explanation

> **Contact is where rotation is decided, and neither component models contact
> as a process.**

- The **trunk** treats contact as something to *predict through*. But the
  outcome of an impact is not determined by observations taken before it, so the
  trunk correctly hedges.
- The **head** treats contact as an *instant to correct at*. But settling is a
  sustained dynamical process, so a gated nudge cannot produce it.

Solving it properly means modelling the contact dynamics — torque about the
contact edge, angular momentum carried through the impact, friction bringing the
body to rest. That is a physics simulator, which is what generated the ground
truth. Recovering it from two frames plus a learned correction is a
categorically harder problem than the one this architecture was built for.

---

## 5. Experiment ledger

Everything tried, in order, with its outcome.

| # | Experiment | Question | Result |
|---|---|---|---|
| — | Two-pass trunk (A1+A2), 209 epochs | Do rigid future tokens and a pose-consistent boundary graph fix rotation? | 49.1 -> 43.0 deg over 209 epochs; converged by ~30 |
| E0 | Loss-geometry bench | Is the geodesic objective badly conditioned? | Yes — U-shaped, minimum at 90 deg |
| E1 | Predictability floor + axis/magnitude split | How much better than an information-free predictor is the model? | 19.5% (rigid). Half the residual is axis error |
| E1b | Angular speed by horizon | Does the model have angular dynamics? | No — flat 0.4-1.0 vs target 8.0 -> 0.6 |
| E2 | Gradient budget | Where does the rotation gradient go? | 65% to frames already within 15 deg; angular terms 0.36% of objective |
| E3 | Micro-overfit, one hard episode | Can the architecture and loss fit rotation at all? | **Yes — 163.7 -> 1.86 deg.** Falsified the loss hypothesis |
| E4a | Chordal objective | Does fixing the gradient allocation help? | +0.12 deg |
| E4b | Rigid/soft family weight | Does removing cohort conflict help? | +0.29 deg |
| E4c | Fixed omega prior (residual) | Does seeding with the observed spin help? | **−16.4 deg (worse)** |
| E5 | Integrated omega with a learned damping gate | Does *controlled* angular velocity help? | No — gate collapsed to 0.002; model switched it off |
| E6 | Contact-timing oracle | Is contact timing the missing information? | **No.** Perfect oracle is worth 0.9 deg |
| E7 | Angular contact expert + stability objective + router fix | Can the head fix the resting pose? | **Failed** — unstable fraction 0.467 -> 0.479 |
| — | Historical angular corrector (archived) | (earlier attempt) | +2.36 deg rotation, false floating 3.97% -> 15.39% |

Two attempts were also made on the resting-pose symptom historically and both
regressed contact quality, which is consistent with section 3.5.

---

## 6. What this establishes, and what it does not

**Established:**

- The trunk is within 2% of the achievable ceiling for **deterministic**
  rotation prediction from two frames, bounded by an oracle with ground-truth
  access.
- The residual error is concentrated post-impact (~75% of the horizon) and is
  not reducible by any predictor tested.
- A contact-gated angular correction on top of a translation-only projection
  cannot repair the resting pose, measured rather than argued.
- The airborne phase contains real unused signal (4.2 vs 16.8 deg), but it is
  worth 0.9 deg overall.

**Not established:**

- That rotation is unpredictable in an absolute sense. These bounds apply to
  single-answer models under the current geodesic objective on this dataset.
- That a **distributional** formulation would fail. If post-impact rotation is
  genuinely one-of-many, predicting several hypotheses and scoring whether the
  truth is among them measures something achievable. **This is the one direction
  the measurements do not close off.**
- That contact-dynamics modelling would fail. It was not attempted.
- Anything about the sealed test, which was never opened.

**Caveats on the evidence:** E4, E5 and E7 are single-seed; both companion
documents require two seeds before promotion. E4's arms use a truncated 8-epoch
horizon and a 120-rollout validation prefix, so their rankings are valid but
their absolute values are not comparable to the full-split numbers. E7 carries
two correctable defects described in section 3.4.

---

## 7. Options from here

1. **Document the bound and stop.** The evidence is unusually strong for a
   negative result: five interventions plus an oracle bound. "Here is the
   ceiling and here is why" is a defensible chapter, and it explains why 209
   epochs and every subsequent attempt land between 43 and 48 degrees.
2. **Change what is predicted.** Multiple hypotheses scored by best-of-k. This
   is the only untested direction with a plausible path, and it is a different
   chapter rather than a tweak.
3. **Model contact dynamics.** Correct in principle, large in scope.
4. **Fix the router anyway.** `material_routed_contact.py:116` is wrong on its
   own terms — it returns a rotation that does not correspond to the position
   beside it the moment any expert rotation is trained. Worth correcting for
   consistency even though E7 shows it does not by itself improve the metrics.

The recommendation is 1 plus 4: publish the bound, and repair the structural
inconsistency because it is wrong regardless of whether it moves a number.


---

## 8. Amendment: E8 and E9 (2026-08-31)

Two probes were run after this document was first written. One of them
substantially revises section 2.

### 8.1 E8 — the target is much more determined than assumed

Pairing 1792 rigid episodes (train + validation) that share a UID, environment
and split, so only the launch differs:

| observation distance | pre-contact divergence | post-contact divergence |
|---|---:|---:|
| 0.00-0.25 (near-identical) | **2.0** | **18.6** |
| 1.0-2.0 | 20.0 | 63.8 |
| unrelated objects | — | 89.6 |

The pre-contact column is a control and behaves correctly (near zero for
near-identical starts, rising monotonically), so the post-contact column is
trustworthy.

Contact amplifies divergence **9.2x**, which is the chaos this document
described. But `18.6` degrees is far from the `89.6` unrelated reference, and
divergence rises steeply with observation distance rather than staying flat.

```text
irreducible post-contact spread (pairwise)   18.6 deg
implied best single-prediction error         ~13  deg
model post-contact error                     46.8 deg
NOT explained by unpredictability            ~34  deg
```

**Roughly three quarters of the post-contact error is recoverable information
the trunk is not using.** The framing in sections 2.3 and 4 — that the model
hedges because the outcome is unknowable — is only partly right. The outcome is
substantially knowable; the model's uncertainty exceeds the task's.

**Caveat that bounds the claim:** E8's pairs share a UID, so it measures *given
this object and a near-identical launch*. The model must generalise across
objects from 198 training UIDs. Part of the ~34 degrees may be a
sample-complexity gap rather than a modelling failure. E3 already ruled out
capacity, so the remaining candidates are inductive bias, data volume, and the
objective.

### 8.2 E9 — impact violence is not the limit, and friction would not help

Stratifying rigid validation by three ground-truth violence measures, the gap
between the model and the identity baseline is **narrowest on the gentlest
impacts** (4.1 deg, 12.2% gain) and **widest on the most violent** (15.8 deg,
19.0%). All three measures agree.

That is the opposite of the friction hypothesis. Gentle impacts contain less
rotation (identity error 33.7 vs 83.3), so there is less to predict and less to
gain. Raising floor friction would lower the reported error by **shrinking the
rotations rather than making them more predictable** — a cosmetic gain.

**Direction 5 is not supported**, and a dataset regeneration is avoided.

### 8.3 E10 — no generalisation gap; the model does not fit what it has seen

Measuring the frozen baseline on the **training** split in eval mode (1584 rigid
episodes, dropout off) gives `47.9` deg, against `44.6` on validation. Train is
*worse*, and the relative gain is the same (20.6% vs 19.5%) — the train split
just holds harder episodes (identity `60.3` vs `55.4`).

```text
E8 floor (achievable)      ~13-19 deg
train error (eval mode)      47.9 deg
validation error             44.6 deg
generalisation gap           none
```

So the ~34 deg identified in 8.1 is **not** a sample-complexity gap, which 8.1
allowed as a possibility. The model fails to fit episodes it has already seen.
This is pure underfitting, and it removes "more data" and "augmentation" from
the recommended path.

An earlier reading of an 8-12 deg train/val gap came from the training-loop
metric, which runs with dropout active on 120 sampled draws; it is a running
diagnostic, not an eval-mode measurement.

### 8.4 What changes

- Section 6's "established" bullet claiming the trunk is within 2% of the
  achievable ceiling is **withdrawn**. The correct statement is that it is at
  the limit of the observed-omega predictor family.
- The diffusion case weakens rather than strengthens. The irreducible spread is
  `18.6` of a `46.8` degree error, so a generative model addresses at most a
  quarter of it. Closing the ~34 degree learning gap matters more.
- Section 3 (the correction head) is unaffected: that failure is structural and
  independent of how predictable rotation is.
- The recommendation in section 7 shifts from "document the bound and stop" to
  "the bound is softer than reported, and the trunk direction is reopened as a
  learning problem rather than an expressiveness one."


---

## 9. Amendment: E11-E13 (2026-09-03)

Three further experiments. Together they identify the bottleneck and reverse
section 8.3's advice.

### 9.1 Capacity is not the constraint

At equal budget and equal LR treatment, quadrupling the parameters
(1.32M -> 5.20M) is never better and clearly worse at larger N: `1.92` vs `3.27`
deg at N=20, `11.35` vs `15.35` at N=50. Scaling the trunk up is ruled out.

### 9.2 Fitting is governed by passes per episode

Holding passes per episode at 160 and varying dataset size gives a flat fit
error across a 10x range (`14.5, 10.2, 13.3, 14.8` deg for N = 20, 50, 100,
200). Pooling every run, fit error depends on passes alone:

```text
   16 passes -> 47.9 deg      (what the deployed 209-epoch run gave each episode)
  160 passes -> ~10-15 deg
  400 passes -> 1.9 deg
 8000 passes -> 0.11 deg
```

The deployed model's `47.9` deg *training* error is precisely what ~16 passes
predicts. It was undertrained.

### 9.3 But fitting better generalises no better

Training the full rigid set toward 160 passes (stopped at 44%, 10.6 hours,
70.7 passes):

```text
                  first half   second half    change
  fit (train)          43.51        32.37     -11.14
  validation           42.52        42.99      +0.47
```

Validation slope is `-0.02` deg per 10k steps over 108,000 steps — flat. The
train/validation gap moves from `-4.2` to `+11.3` deg and widens.

**Training error can be driven down 11+ degrees with no effect whatsoever on
validation.** This is memorisation.

### 9.4 The bottleneck, finally

Validation has never moved from `43-45` deg — not across objectives, cohort
weights, angular parameterisations, model widths, or ten hours of dedicated
training. The model memorises its ~99 rigid training objects instead of learning
a rule that transfers to unseen ones.

**The ceiling is generalisation, not fitting, capacity, or the loss.**

### 9.5 What changes

- Section 8.3's withdrawal of "more data" and "augmentation" is itself
  **withdrawn**. It rested on E10 finding no generalisation gap — a correct but
  premature measurement, since a model that has not fitted its training data
  cannot display one. Now that it fits, the gap is `11.3` deg and growing.
- **More objects** becomes the leading lever. 99 rigid UIDs is very few for a
  shape-dependent contact response.
- **Rotation augmentation about the gravity axis** is free and currently absent
  from the loaders entirely.
- **Longer training is settled and closed.** It reliably improves fitting and
  buys nothing on validation, so it is not worth further compute.
- Section 3 (the correction head) remains unaffected; that failure is
  structural.
