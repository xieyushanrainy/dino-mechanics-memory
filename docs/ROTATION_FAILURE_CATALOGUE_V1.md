# The rotation plateau: a catalogue of what failed, and why

**Date:** 2026-09-29
**Scope:** every rotation experiment on `ys/rotationfixattempt`, E1–E21
**Sealed test:** never used for training or selection. Inference-only where noted.

---

## The one-line result

Validation rotation error sat at **43–45°** across twenty-one experiments. It is
not capacity, not optimisation, not the loss metric, and not the architecture. It
is the **conditional mean of a genuinely multimodal target** — and the target's
own irreducible spread is **16.9–18.6°**, so roughly half the gap was real
headroom that no point-estimate objective could ever reach.

Twelve of the twenty-one experiments are negative results. Five overturned an
earlier conclusion of mine. That record is the contribution: each failure has a
measured mechanism, and three separate attempts to *learn* a fix failed in three
distinguishable ways.

---

## 1. The record

Validation rotation error in degrees unless stated. Baseline for most of the
sequence: **44.6** (deployed trunk, rigid validation), identity hedge **55.4**.

| # | Experiment | Result | Verdict |
|---|---|---|---|
| E1 | Predictability floor, axis/magnitude split | model 44.6 vs identity 55.4 — worth 19.5% | trunk barely beats doing nothing |
| E1b | Angular dynamics profile | free spin prior **1.1°** at H1; identity 8.3; model **18.8** | the model is 17× worse than a parameter-free prior |
| E2 | Gradient budget attribution | geodesic loss spends its budget on already-correct frames; angular terms inert | ✗ not a loss-weighting problem |
| E3 | Micro-overfit one episode | 163.7° → **1.86°** | ✗ architecture and loss are both expressive enough |
| E4 | Angular-state parameterisation | 66.3 vs 49.9 — **worse** | ✗ cheap angular-state fix fails |
| E5 | ω-integrated head | optimiser switched the mechanism off | ✗ |
| E6 | Perfect contact-timing oracle | 44.6 → 43.7 — worth **0.9°** | ✗ contact timing is not the bottleneck |
| E7 | Angular contact expert | failed its primary gate | ✗ |
| E8 | Outcome divergence (ground truth only) | near-identical launches diverge **16.9°** (18.6 post-contact); unrelated pairs 89.6 | **the target is multimodal** |
| E9 | Impact violence | gap flat at 8.6/9.7/9.1/15.7 by approach speed | ✗ violence does not limit predictability |
| E10 | Train-split fit, eval mode | train 47.9 vs validation 44.6 | ✗ no generalisation gap — pure underfitting |
| E11 | Capacity, width 128 vs 256 | 4× params (1.32M → 5.20M) **never better**, clearly worse at larger N | ✗ capacity is not the constraint |
| E12 | Passes per episode | fit is a clean function of passes alone: 16→47.9, 160→~12, 8000→0.11 | fitting is governed by passes, not dataset size |
| E13 | Long training, 112k steps | fit **−11.14**, validation **+0.47** (flat) | ✗ fitting harder does not generalise |
| E14 | SO(3) equivariance about gravity | panels within noise | ✗ already equivariant; augmentation buys nothing |
| — | Stability as a loss term, 6 configs | learns **0.8–1.8°** with ~58° available, converges in 1–6 epochs | ✗ **cannot be learned** |
| — | Deterministic stable-pose projection | unstable rest 0.4661 → 0.2865; penetration 0.0000 preserved | ✓ works as refinement |
| E15 | K-way winner-take-all mixture | best-of-8 **30.34**, clears matched-spread null by **+27.72** | ✓ **multimodality confirmed** |
| E16 | Head assignment vs observation | **0.96× chance** at near-identical starts, flat in every bin | outcome multimodality, not input routing |
| E17 | Committing to one pose | no collapse rule beats the 45.67 single head; confidence-pick worst at 55.65 | ✗ **no selector can work** |
| — | R1, direct 9D head | **−9.92** under a point objective, **+3.14** under best-of-5 | registered prediction, confirmed |
| — | Contact tokens, 2 seeds | +0.558 (seed 42), **−0.14** (seed 123) | ✗ noise |
| E18 | Flow-matching generative head | min-of-8 **33.03** — loses to the mixture's 30.34 | ✗ |
| E19 | Is the flow calibrated? | Spearman **+0.057** — one fixed width everywhere | ✗ **uncalibrated** |
| E20 | Is uncertainty predictable at all? | Spearman **+0.429** over 3 seeds, supervised | ✓ **the one positive** |
| E21 | Is E8's floor a pairing artefact? | partial correlation **−0.011** | ✓ E8 survives |

---

## 2. The five reversals

Each of these was a conclusion I stated, then had to withdraw when a later
measurement contradicted it. They are listed because the sequence of corrections
*is* the method.

**R1. "The target is unpredictable." (E6 → E8)**
E6 showed a perfect contact oracle was worth 0.9°, which I read as the model
being near the achievable ceiling. E8 measured the target's *own* spread at 16.9°
against a model error of 46.8° — three quarters of the error was not explained by
unpredictability. E6 had bounded a predictor *family* (things built from observed
ω), not the information.

**R2. "Predictable but unlearned, with a generalisation gap." (→ E10)**
The apparent gap came from reading `train_metrics` in `history.json`, which is a
running diagnostic *under dropout*. Measured properly — whole split, eval mode —
there was no gap at all.

**R3. "No gap, pure underfitting, more data won't help." (E10 → E13)**
Also wrong, and for an instructive reason: **a model that has not fitted its
training data cannot display a generalisation gap**, because train and validation
are bad for the same reason. Once E13 trained it far enough to fit (−11.14° on
train), the gap appeared and widened to +11.3°.

**R4. "R1 before R2b — they are independent faults." (→ Stage 3)**
They are not independent. Fixing the *estimator* while keeping a point-estimate
*objective* moves the model **toward** the conditional mean. A direct 9D head
under squared Frobenius is the purest possible mean-estimator — `E[R]` is its
exact minimiser — which is why it lost by 9.92° under a point objective and
gained 3.14° under best-of-K.

**R5. "The mixture is winning by breadth." (→ the jitter null)**
The per-head profile at K=8 spanned 30–90°, which looked like one good head and
seven bad ones. Wrong: per-head error is a mean over *all* episodes, so a head
specialising on one eighth of them scores badly on average while being excellent
on its share. The null settled it.

I also predicted the null would *show* an artefact, and it showed the opposite —
random scatter is strictly **harmful** on SO(3), because a random rotation almost
never points along the error direction, so magnitudes compose instead of
cancelling. My geometric intuition was unreliable; the controls were not.

---

## 3. What the failures rule out, grouped

**Not the model.** Capacity (E11: 4× worse), expressiveness (E3: fits one episode
to 1.86°), equivariance (E14: already equivariant), architecture depth/width
(Stage 5: 1.26M and 4.99M identical to two decimals).

**Not the optimisation.** Loss metric (chordal +0.12°), cohort weighting (+0.29°),
training length (E13: validation flat over 108k steps), angular parameterisation
(E4, E5, E7 — three designs).

**Not the contact model.** A *perfect* contact-timing oracle is worth 0.9° (E6);
impact violence does not stratify the gap (E9).

**Not the data volume, in the way first assumed.** E12 showed fitting is governed
by passes per episode, not dataset size — flat across a 10× range of N.

**It is the objective.** E8 + E15 + E16 + E17, four independent measurements.

---

## 4. Three attempts to *learn* a fix, three failures

This is the pattern I would put at the centre of a write-up.

| what we tried to learn | ceiling reached | mechanism |
|---|---|---|
| static stability, as a loss term | **0.8–1.8°** across six configs, converging in 1–6 epochs with ~58° available | **optimisation barrier** — escaping a balanced pose needs a large rotation *through* poses that score worse, and gradient descent will not take that step |
| which mode occurs | **0.96× chance** | mode choice is **independent of the observation**, so no function of the observation — learned or otherwise — can predict it |
| calibrated uncertainty, generatively | **+0.057** vs **+0.429** supervised | a **marginal** fit minimises the loss; each conditioning is seen once, so conditional spread is never rewarded |

Each has a deterministic or supervised counterpart that *does* work:
non-penetration and stable-pose projection (0.0000 penetrating frames, unstable
rest 0.4661 → 0.2865); the discrete mixture for samples; the E20 head for
uncertainty. **The problem resists learned solutions in three distinguishable
places, and yields to explicit ones in all three.**

---

## 5. What survives

**The diagnosis.** The plateau is the conditional mean of a multimodal target.
Four independent measurements, each with its artefact controlled:

1. **E8** — irreducible spread 16.9° (18.6 post-contact); pre-contact control at
   2.0° validates the pairing, and the unrelated-pair reference of 89.6° shows
   the observation is highly informative.
2. **E15** — best-of-8 reaches 30.34° and clears a matched-spread jitter null by
   +27.72°, a margin that *grows* with K (the opposite of hedging).
3. **E15, inverted** — averaging those same heads reproduces the plateau
   (42.32 → 47.49 as K grows). Five good answers averaged are worse than one.
4. **E16** — head choice at 0.96× chance in every bin, while outcome divergence
   climbs steeply. Outcomes depend on the observation; *which mode* does not.

**E21 defends the foundation.** E8's descriptor carries no orientation, so I
suspected it was mistaking pose differences for physical stochasticity —
PhysiFormer conditions on full vertex positions, which is what raised the
question. Within every kinematic bin, pose difference changes divergence by
nothing (16.9 vs 16.9 in the closest bin); partial correlation **−0.011**. The
multimodality is genuine sensitivity to friction, restitution and micro-contact
geometry, not hidden pose information.

**One positive.** E20: outcome uncertainty *is* predictable from the observation,
Spearman **+0.429** (0.436/0.514/0.337 over three seeds, each holding out
different objects). A 13k-parameter head on features already computed. It cannot
say *which way* an object topples — E16 forbids that — but it ranks which
predictions to distrust. A triage signal, not a calibrated magnitude: the MAE
gain over predicting the mean is only 0.93–3.29°.

**Two working components.** The discrete mixture (K=8) for samples; the
deterministic non-penetration and stable-pose projection for physically valid
resting poses.

---

## 6. Methodological traps, and how each was caught

Recorded because several nearly produced a confidently wrong result, and the
pattern is consistent: **the convenient metric hid the failure; the honest one
found it.**

| trap | how it would have misled | caught by |
|---|---|---|
| `support_margin` surrogate divided by contact spread | balancing on a point scored *well*; reported a 3.5× improvement on an impossible pose | **rendering the video** |
| Dropout-inflated `train_metrics` | invented a generalisation gap (R2) | measuring in eval mode |
| Fixed epochs across widths | 3 of 4 width-256 cells still descending at the cap | equal-budget rerun |
| Family weight inside a normalised mean | `sum(e·w·m)/sum(w·m)` cancels a constant `w` at batch size 1 — a silent no-op | synthetic check |
| Pose-token channel scaling | COM 20× rotation, so rotation was effectively unsupervised — loss curve looked healthy | rotation-error metric |
| LR plateau keyed on a sample statistic | 4 spurious halvings in 480 steps | reading the curve |
| Worthless anchor for the flow | constant-ω prior scores 73.30 vs 73.88 for doing nothing | measuring the prior |
| Trunk pose head silently not loading | flow anchored on noise | strict `load_state_dict` |
| min-over-K without a null | an artefact would have looked like the headline result | **the jitter null** |
| Folding orientation into pair distance | compared a 0.5–1.0 bin against a 2.0–4.0 bin | noticing empty near bins |
| `--exclude='*.pt'` after the path in `tar` | 74 MB bundles instead of KB (benign — it let the nulls run locally) | file sizes |

Four of the Stage 5 bugs produced **healthy, descending loss curves**. Only the
task metric exposed them. That is the argument for reporting min-over-N,
committed pose, spread and plausibility at every checkpoint rather than a loss.

---

## 7. What I would not try again, and what is left

**Closed.** More capacity; more training length; loss-metric variants; angular
re-parameterisation; contact-timing work; rotation augmentation; learning
stability as a loss; learning a mode selector; copying PhysiFormer's architecture
at this data scale.

**Why PhysiFormer works and this does not.** 100,000+ training trajectories
against our 1,584, and exact per-vertex positions *and velocities* as initial
state against our two observed frames. Their own notes attribute their
multimodality to the same cause we measured — unobserved friction and restitution.
The gap is **data density**, not architecture: at 100k trajectories the
conditioning space is dense enough that neighbours supply the conditional
distribution, which is precisely the mechanism E19/E20 identified as missing.
Copying an 85M DiT into 1,584 episodes would overfit harder than Stage 5 already
did.

**Untested and cheap.** Scale the flow's sampling noise per episode by E20's
predicted uncertainty — both components are trained, and it directly attacks the
identified mechanism. x-prediction with a velocity loss instead of v-prediction.

**Untested and expensive.** Sibling-batched training (several outcomes per
conditioning); independent ensembles rather than shared-body heads;
re-simulating one initial condition many times; **more observed frames**, which
would lower E8's floor itself rather than chase it.

**Never rebuilt.** The deployed five-stage routed stack (frozen trunk → DINO
material gate at hard thresholds 0.630594/0.819128 → expert *or* pass-through →
corrector). Every rotation experiment here used the single-model rigid-only
trunk, so the granularity critique in `ARCHITECTURE_REVAMP_V1.md` §2.3 remains
**untested**.
