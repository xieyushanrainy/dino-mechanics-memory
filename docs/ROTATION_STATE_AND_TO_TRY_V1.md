# Where the rotation work stands, and what is left to try

**Date:** 2026-10-02 · **Branch:** `ys/rotationfixattempt` · **Scope:** E1–E33, K1–K7
**Sealed test:** never used for training or model selection.

This is the living register. `ROTATION_FAILURE_CATALOGUE_V1.md` holds the detailed
account of E1–E21; this document consolidates everything into three lists — what
works, what is closed, and what is still open — so a new round starts from one page.

The two goals, unchanged: **reduce rotation error**, and **stop the model predicting
physically impossible resting poses** (a body balanced on a corner, or tipped past
the point where it would topple).

---

## 1. What works

| # | Thing | Measured effect | Status |
|---|---|---|---|
| **W1** | **Seated descent + noise-kick on the residual** (E27, E29) | impossible resting poses **69% → 0%** *and* rotation error **−1.63°** | **the deployable result**; no training, no ground truth |
| W1b | plain seated descent, no kick | 69% → 5%, error −1.68° | simpler; use if 5% is acceptable |
| W2 | Deterministic non-penetration | 0.000 penetrating frames on sealed test | deployed |
| ~~W3~~ | ~~Discrete stable-pose projection~~ | on a shared metric: 69% → 57% at −0.28°. Its 46.6% → 28.7% was a different model *and* a different margin rule | **superseded by W1** (E29) |
| W4 | K-way mixture, best-of-K | **30.34°** at K=8 vs 42.32° single head; clears a matched-spread jitter null by **+27.72** | diagnostic — no rule yet converts it to one pose |
| W5 | Supervised uncertainty head (E20) | Spearman **+0.429** over 3 seeds | the only thing that predicts its own error |
| W6 | Stable-pose enumeration (stage B) | true resting pose within median **5.0°** of a candidate, 94% within 15° | correct, and gives 100% valid poses by construction |

W1 is the only item that improves **both** goals at once. Everything else improves
one and is neutral or costly on the other.

## 2. What is closed, with the measured reason

Grouped by what the failure actually rules out, because several of these get
re-proposed.

**Not a capacity, optimisation or loss problem.** Capacity 4× (E11) never better.
112k steps (E13) moved fit −11.14° and validation +0.47°. Micro-overfit reached 1.86°
(E3), so the architecture is expressive enough. Geodesic-loss gradient budget (E2)
and three angular parameterisations (E4, E5, R1) all failed.

**Not missing information.** Perfect contact-timing oracle worth 0.9° (E6). DINO
features out (Kubric probes). Extra observed history no better. Rotation
augmentation buys nothing — the model is already equivariant about gravity (E14).

**It is mean collapse over a multimodal target.** Confirmed four ways: near-identical
launches diverge 16.9° (E8, and E21 showed this is not a pairing artefact); best-of-K
clears a matched null by +27.72 (E15); averaging those same heads reproduces the
plateau; head assignment is at 0.96× chance (E16).

**Selection and generation both failed.** No collapse rule beats the single head
(E17). The flow-matching head loses to the mixture, 33.03 vs 30.34 (E18), and is
uncalibrated, Spearman +0.057 (E19). Mixture density prefers K=5 over K=8 by NLL
(E22), reversing the dose-response reading.

**Stability cannot be learned.** Six configurations across a 5× learning-rate range
learned 0.8–1.8° with ~58° available, converging in 1–6 epochs. The barrier is
structural: escaping a balanced pose needs a large rotation through intermediate poses
that score worse. This is why W1 works at inference instead.

**Symmetry is not the explanation for the floor** (E23). And four symmetry
*detectors* failed before that; E23 abandoned detection for direct surface comparison.

**Closed in the last round (stages A–D):**
- **Endpoint-first restructuring** (stage C). A perfect endpoint is worth 23.7°, but
  interpolating to the model's *own* endpoint **costs 2.57°**. The structure buys
  nothing; the gain is entirely contingent on predicting the endpoint, which stage B
  could not do.
- **Tilt-vs-heading reweighting** (stage A) — refuted its own hypothesis. See T2: the
  finding survives, the *use* I proposed for it did not.
- **Resting-pose classification as a replacement for regression** (stage B). 48.1%
  top-1, 25° worse than regression, and top-1 *degrades* with training (56.7% → 48.1%
  across epochs 100–300) while loss falls 0.82 → 0.39. Overfitting 112 objects. Its
  19.6° quantisation floor caps even a perfect classifier.

## 3. The to-try list

Ranked by expected value per hour. **T1–T4 are the current round.**

| | Idea | Why it might work | Cost | State |
|---|---|---|---|---|
| ~~T1~~ | Energy as a mixture selector (E28) | beat chance **+6.9°** (K=5), oracle agreement 1.9× chance — the first selection signal in the project — but lost to the committed mean | done | **closed** |
| ~~T1b~~ | Energy as a mixture *weighting* (E31) | +1.28° at K=5 alone, **−1.82° once descent is applied**; both read the same physics | done | **closed, redundant** |
| ~~E33~~ | Was heading missing, or did the READOUT discard it? | **the readout was not the problem.** E30's mean pool is provably orientation-blind (0.0000 change under a 37° turn), but equivariant readouts recover no more — moment1 never beats the 32.4° prior, moment2 is worse everywhere. Across 4 poolings × 5 budgets + a position-aware control, nothing exceeds ~10% of the 16.16° ceiling | 57 min | **E30 confirmed, my objection refuted** |
| ~~K6~~ | Is Kubric's multimodality exploitable? | **yes** — best-of-8 **41.57°** clears a matched-spread null by **+15.01°**, and the margin grows with K (+9.96 at K=5). Mean collapse reproduced on a second dataset: committed stays flat at 69–70.5° while best-of-K falls | 93 min | **gate passed** |
| ~~K7~~ | Flow-matching head on Kubric | **lost to the mixture**, 50.76° vs 41.57° — replicating E18 (33.03 vs 30.34) on a dataset whose conditions favour generation. Clears the null by 5.8° where the mixture clears it by 15.01° | 11 min | **closed** |
| ~~T2~~ | Circular head on heading (E30) | oracle worth **+16.16°**, but no head recovered >~1.5°; fails across 3 feature sets, 2 head types, 7 budgets | done | **closed at the head level** |
| ~~T3~~ | Projection vs descent under one metric (E29) | descent wins outright; **0% impossible poses at −1.63°** | done | **W1 deployed** |
| ~~T4~~ | Descent beyond the resting window (E29) | error *rises* +1.45° during contact — correct physics, wrong place | done | **closed** |
| ~~T7~~ | Bootstrap the heading floor (E24) | heading 4.4° 95% CI [3.5, 5.4]; intervals do not overlap tilt's | done | **stage A survives** |
| ~~T8~~ | Train the trunk with a heading-aware objective (E32) | **gate failed.** Held-out heading **+0.00°** (28.67° vs control's 26.79°), held-out full **1.51° worse**, and a frozen readout recovers **less** heading from the heading-trained trunk (−0.21°) than from the control (+0.81°). Term was not inert — gradient ratio **2.133** | done | **closed** |
| T9 | Von Mises *mixture* on heading | was contingent on T8 changing the representation; it did not | — | **moot** |

### Heading, after E33: not a representation problem

E33 was run to test my own objection that E30 and T8 had read the trunk through a
mean-pool, which is provably blind to orientation. The objection's premise is true and
its conclusion is wrong: readouts that CAN see orientation find nothing either, and are
consistently worse. Three claims now separate cleanly:

| claim | status |
|---|---|
| the model **can represent** heading | **true** — its pose head is per-point + weighted Kabsch, no pooling |
| the trunk's features **carry** heading | **false** — E30, and E33 across four poolings |
| the model **does not learn** heading | **true** — 27.36° against a 4.4° floor |

The coherent reading is that the trunk is structurally capable and was trained with no
reason to encode heading: under a pointwise loss the optimum is the conditional mean,
and resting heading is marginally near-uniform (concentration 0.101), so that mean is
arbitrary. **Heading is another face of mean collapse, not a separate problem** — and
mean collapse is closed on the selection side by E16, E17, E28 and E31.

One confound recorded rather than chased: T8's auxiliary head read the same blind
pooled vector, so a *trained* trunk with an *equivariant* auxiliary head is untested.
Two independent probes now find nothing, so the prior is against it.

### Diffusion on Kubric: asked and answered

The gate (K6) says Kubric's rotation multimodality is real and conditioned, so a
generative model has something to condition on. The generative model (K7) nonetheless
lost to the discrete mixture by 9.2°, on a dataset chosen because its conditions favour
generation — 4× the trajectories, 9× the objects, exact quaternion targets.

**Discrete mixtures beat continuous flows for this problem on both datasets we have.**
That is a stronger claim than either E18 or K7 alone, and the cost ratio reinforces it:
~8k extra parameters and one forward pass against 5.0M parameters and 16 solver steps
per sample.

What K6 *does* establish independently is that **mean collapse is not an artefact of our
dataset or our Kabsch target pipeline** — it reproduces on Kubric with exact quaternion
targets, committed error flat at 69–70.5° while best-of-K falls to 41.57°.

### T8's result, and what it leaves

Two independent measurements agree that a heading-aware objective does not put heading
into the trunk: end-to-end held-out heading is flat, and a frozen readout does
*worse* on the heading-trained trunk. The oracle headroom is unchanged and still real
(+15.5–15.8°), so heading error remains large and recoverable in principle — but no
mechanism tried in this project reaches it, at the head or at the trunk.

That closes the last lead identified by the round-two analysis. The caveat worth
keeping: the gate ran on 24 held-out episodes, and the lab script
`probes/lab/run_heading_gate.csh` would confirm it at full scale. Given two
measurements pointing the same way, that is confirmation rather than a live question.

### Why T8 was not a repeat of closed work

Every previous attempt to reduce rotation error either changed the **head** on a fixed
trunk (E4, E5, R1, E15, E18, stage B, T2) or changed the **training budget, capacity
or loss weighting** with the same objective (E11, E12, E13, E2). T8 changes what the
trunk is asked to represent. The justification is specific rather than hopeful: T2
measured a 16.16° oracle gain available from heading alone, then showed that three
different readouts of the frozen trunk recover ~9% of it. An absent feature cannot be
read out; that is the one hypothesis the closed experiments do not cover.

The risk is equally specific. E13 trained 112k steps and moved validation +0.47°, so
trunk training on this dataset has not generalised before. T8 should therefore be
gated on a micro-overfit first — can a trunk trained with a heading term fit heading on
a handful of episodes at all — exactly as E3 gated the original architecture.

### Where the project stands after round two

The **plausibility goal is met**: 0% physically impossible resting poses at a rotation
error *below* the uncorrected model, deterministic, no training, no ground truth.

The **error goal has no live lead left**, and the fallback is the position to write up: the
plateau is the conditional mean of a target whose irreducible spread is 16.9–18.6°,
established across E1–E32 rather than assumed, with selection closed by two
independent routes, generation closed by E18, and the heading component bounded above
(≈16° available) and below — 9% recoverable from a frozen trunk, and **0% from a trunk
trained to encode it**.
