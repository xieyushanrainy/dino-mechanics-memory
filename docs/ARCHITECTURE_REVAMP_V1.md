# Architecture revamp v1 — what the literature says about the wall we hit

> **AMENDED 2026-09-16 — R2b withdrawn.** Stage 5 built the generative head this
> document recommended and it does **not** beat the twenty-line winner-take-all
> mixture (33.03 vs 30.34 min-over-K), nor is its uncertainty calibrated
> (Spearman +0.057). See `STAGE5_RESULTS_V1.md`. The recommendation did not
> survive its own test; §3's R2b should be read as a tested-and-rejected
> hypothesis, not a plan.
>
> R1 was also **wrong as sequenced** — see the correction already noted in
> `R1_ABSOLUTE_POSE_HEAD_ANALYSIS_V1.md`: the estimator and the objective are not
> independent faults.
>
> What survives from this document: the diagnosis in §2 (mean collapse over a
> multimodal target), confirmed four ways in
> `ROTATION_MULTIMODALITY_RESULTS_V1.md`; §2.5's finding that plausibility
> belongs in refinement rather than a loss; and §2.3's observation that the
> deployed routing stack is over-granular — untested, since no stage rebuilt it.

**Date:** 2026-09-09
**Status:** proposal, nothing implemented
**Inputs:** `ROTATION_BOTTLENECK_PROBE_RESULTS_V1.md`, `ROTATION_CONCLUSIONS_V1.md`,
`ROTATION_NEXT_DIRECTIONS_V1.md`, plus a literature scan of 2024-09 → 2026-09.

---

## 0. The one-paragraph version

Our validation rotation error has been pinned at 43–45° through every intervention
we tried. The literature scan says this is not a coincidence and not a tuning
problem: we are point-estimating a target we ourselves measured to be multimodal,
with a rotation estimator that has no rotation head and puts an SVD in the
training graph. Both are known, named, published failure modes. The proposed
revamp is one unified conditioned model in place of the five-stage routed stack,
with (a) a direct absolute pose head, (b) a generative head over the horizon,
and (c) physical plausibility moved permanently to inference-time refinement,
which is where every paper in this space puts it.

**The cheapest decisive experiment is not the revamp.** It is a best-of-K
mixture head, roughly twenty lines, which tests the central hypothesis before we
spend weeks on it. That is R2a below.

---

## 1. What we actually established

Restated compactly, because the argument below leans on all of it.

| # | Finding | Source |
|---|---|---|
| F1 | Irreducible outcome spread from two frames is **18.6°**; model error **46.8°** | E8 |
| F2 | Validation pinned **43–45°** across capacity (4× params *worse*), loss metric (chordal +0.12°), cohort weighting (+0.29°), training length, contact-timing oracle (0.9°), two angular parameterisations, rotational symmetry (already equivariant) | E9–E13 |
| F3 | Training fit falls 11°, validation **dead flat** | E13 |
| F4 | Learned stability correction saturates at **0.8–1.8°** across six configs with ~58° available, converging in 1–6 epochs | `runs/angular_sweep_v1` |
| F5 | Deterministic stable-pose projection succeeds where the learned version failed | `stable_pose_projection.py` |

F1 is the load-bearing one and it is ours alone: **we measured the target's own
spread.** Very few papers in this space do. Keep it.

---

## 2. The diagnosis, re-read through the literature

### 2.1 Mean collapse explains F2, F3 *and* the impossible-balance poses

The clearest statement of the mechanism, from the 2025–26 world-model literature:

> Deterministic predictors trained with pointwise regression losses fundamentally
> cannot represent multimodal dynamics. When trained with ℓ2 loss on a bimodal
> distribution, deterministic predictors collapse to the conditional mean, which
> lies between modes and **corresponds to no valid future**.

And, from the inverse-problems framing:

> A single observation may correspond to multiple physically valid
> configurations, and unimodal predictors return convex averages of these
> solutions, producing estimates that **may not correspond to any realizable
> physical state**.

Our model is a deterministic regressor trained with geodesic/chordal loss. F1 is
a direct measurement that the target is multimodal. So the theory predicts, for
us specifically:

1. A plateau that capacity, training length, and loss-metric changes do not move
   — because the conditional mean is the *correct* minimiser of our objective,
   and we are already finding it. **This is F2 and F3, exactly.**
2. Predictions that are physically invalid rather than merely inaccurate.

Point 2 is the part I had not connected before, and it is the reason to take
this seriously: **the conditional mean of two valid resting poses is a pose
balanced between them.** The rotation plateau and the "impossible balance"
resting poses you flagged on `3ab23db8…` are not two bugs. They are one bug,
seen from two directions. A model averaging "falls left" and "falls right"
outputs "stands on its edge" — which is precisely what the render showed, and
precisely what `support_polygon.py` now scores as unsupportable.

**Confidence: high on the mechanism, untested on our data.** R2a tests it.

### 2.2 The rotation estimator is structurally handicapped — two separate faults

**Fault A — there is no rotation head.** `PointwiseKabschRotation` predicts a
per-point 3D offset and a per-point confidence, then recovers rotation by
weighted Kabsch, i.e. an SVD. The gradient path for every rotation loss is
`geodesic → SVD backward → covariance → per-point offsets`.

A 2026 gradient analysis of exactly this choice ("Training Without
Orthogonalization, Inference With SVD", arXiv 2604.05414) derives the SVD
Jacobian spectrum for 3×3 matrices and finds:

- **Two-thirds of the gradient energy is discarded.** SVD backprop retains only
  the 3-dimensional tangential component and throws away the 6-dimensional
  normal component that encodes distance from SO(3).
- Condition number κ = (s₁+s₂)/(s₂+s₃); spectral norm blows up as O(1/s₃)
  whenever the predicted matrix is far from SO(3).
- Their recommendation is explicit: **regress 9D directly during training
  (κ = 1, perfect conditioning), project with SVD only at inference**, where it
  cuts expected squared Frobenius error to 1/3 under isotropic noise.

We do the exact opposite, on every training step, in the innermost loop.

**Fault B — every rotation output in our codebase is a bounded residual.** I
checked all of them:

- Trunk: Kabsch on offsets bounded by `max_offset * tanh(...)`.
- V3 expert: `rotation = proposal_rotation[:, frame] @ axis_angle_rotation(angular_gate * max_angle * tanh(...))`, applied recurrently, frame by frame.
- `omega_integrated` probe: `R_t = R_{t-1} @ Exp(gate·ω_observed + δ_t)` with δ zero-initialised.
- Angular expert: bounded `axis_angle` delta on the proposal.

**Not one design in the experimental record ever predicts an absolute rotation.**
They are all small corrections composed step by step on top of a prior. A large
rotation is reachable only as an accumulation of many consistent small ones, and
the intermediate poses along that path score *worse* on the loss. That is a
textbook optimisation barrier and it is the mechanism behind F4's 0.8–1.8° wall.

This matters for how we read F2: "two angular parameterisations failed" is
**much weaker evidence than I previously treated it as.** Both failures share
the residual-composition structure. Absolute pose regression with a direct
matrix head is genuinely untested here — it is not a repeat of anything.

**Confidence: high.** This is a code fact plus a published gradient analysis.

### 2.3 The stack is too granular — the field consolidated, we did not

Your instinct is right, and there is a clean reference point. WorldParticle
(arXiv 2605.15305, May 2026) runs **one** transformer architecture, 156.73M
parameters, across cloth, elastic solids, Newtonian and non-Newtonian fluids,
granular media and molecular dynamics. Two design choices are directly relevant:

- **Material is conditioning, not routing.** Per-particle attributes (mass,
  material parameters) are concatenated into token features. No router, no
  material-specific branches. "The network learns to interpret attributes."
- **Prediction–correction split.** An explicit integrator advances particles
  under known external forces; the network predicts only the residual (ΔX, ΔV).
  It never has to learn free-fall.

Against that, our stack is: frozen global trunk → DINO material gate with
**hard-coded thresholds 0.630594 / 0.819128** → V3 linear rigid expert *or* soft
pass-through → deterministic corrector. Five stages, trained in separate phases,
each with its own failure mode, and a discrete routing decision in the middle
that no gradient crosses. The granularity is not just inelegant; the hard gate
means a borderline object gets a discontinuous prediction, and the frozen trunk
means the rotation pathway in §2.2 can never be repaired downstream.

Worth noting: our deterministic non-penetration projection **is** a
prediction–correction split, and it is the part of the system that works. The
proposal below generalises what already works rather than replacing it.

### 2.4 The nearest published system to our problem

ObjectForesight (arXiv 2601.05237, January 2026) is the closest match I found:
short video → future 6-DoF poses of rigid objects.

| | ObjectForesight | Ours |
|---|---|---|
| Observation | 3 RGB frames + mono depth | 2 frames + DINO |
| Pose token | 9D `[u=x/z, v=y/z, s=log z, r_6D]`, channel-standardised | com + rotation matrix |
| Encoder | PointTransformerV3 on anchor geometry, FiLM context, attention pooling → 512D | frozen physical trunk |
| Head | **diffusion transformer on pose tokens**, v-parameterisation, AdaLN-Zero | deterministic residual |
| Horizon | whole horizon at once (H=8) | recurrent, frame by frame |
| Losses | v-loss (SNR/p2) + geodesic aux (λ_R=2.0) + trans aux (λ_trans=20.0) + SE(3) vel/acc reg (λ_vel=0.5, λ_acc=0.1) | geodesic/chordal |
| Rotation error | ARE **7.98°**, FRE 13.93° | 43–45° |

**Do not read that last row as a gap to close.** Different data (EPIC-Kitchens
egocentric, human-manipulated objects), different horizon, different observation
budget, and their objects are largely *carried*, not ballistic-then-settling. The
number is not comparable to ours and I would not put the comparison in a paper.
What transfers is the **shape** of the architecture: object-level pose tokens, a
generative head, whole-horizon prediction, and geodesic loss as an auxiliary on
top of a generative objective rather than as the primary objective.

Their own ablation is also a warning worth heeding: models trained at H=32 were
"significantly worse at shorter horizons" from gradient dilution. Horizon length
is a real hyperparameter, not a free choice.

### 2.5 Plausibility as refinement is the field standard — we independently rediscovered it

F5 is not an embarrassment, it is the consensus design. The support-polygon
criterion we now implement in `support_polygon.py` is stated in the literature
in exactly our terms:

> For stability, the center of mass projected in gravity direction must intersect
> the support polygon (convex hull of supported points).

And it is consistently applied as **post-hoc refinement**: SporeAgent, Phys-Pose
(non-penetration + gravitational support as post-processing, SOTA on BOP), and
"Geometrically Plausible Object Pose Refinement using Differentiable Simulation"
(arXiv 2603.20992, 2026). Your discomfort about "deterministic steps inside the
model" is answered by the field: nobody learns this. Keep the projection, and
stop treating it as a compromise.

### 2.6 One caution about "architectures already there that learn motion"

RigidBench (arXiv 2608.15555, August 2026) evaluated eight video generation
models on simulator-grounded rigid-body tasks with 6-DoF ground truth, and found
**no model leads on all ten measurements** and — the striking one — higher SSIM
correlates with *larger* 3D trajectory error, r = 0.89. Visual plausibility and
rigid-body accuracy are anti-correlated across current models.

So the premise that motion is broadly solved does not hold for the quantity we
measure. That is good news twice over: we are not merely behind, and there is
room for a contribution.

---

## 3. Proposed architecture

One model. Material as conditioning. Explicit predictor + learned residual.
Generative pose head. Plausibility at inference.

```
  two frames ──► geometry/appearance encoder ──┐
                 (DINO + point encoder)         │
                                                ├──► conditioning vector c
  material p_soft (continuous, not a gate) ─────┘     (FiLM / AdaLN-Zero)
                                                        │
  explicit predictor: ballistic integration ────────────┼──► X̃, Ṽ
  under gravity (no learning)                           │
                                                        ▼
                     generative pose head over the WHOLE horizon
                     absolute 9D rotation + com, per frame
                                                        │
                                                        ▼
                     inference-time refinement (deterministic)
                     non-penetration ∘ stable-pose projection
```

### The changes, ranked by evidence-per-unit-of-work

**R1 — Give rotation a real head; take SVD out of the training graph.**
Replace the Kabsch-on-offsets pathway with direct 9D absolute rotation
regression per frame. Train with chordal loss in matrix space against the SO(3)
target. SVD-project only at inference. Drop `max_angle * tanh` bounding —
predict absolute pose, not a per-frame delta.

*Why first:* it is a head swap on existing data and an existing trunk, it
removes both faults in §2.2 at once, and it is falsifiable in a day. It is also
the honest way to retire the "rotation is unlearnable" reading of F2, which
§2.2 shows was never properly tested.

**R2a — Best-of-K mixture head. Do this before anything expensive.**
K parallel pose heads, winner-take-all loss (backprop only through the head
closest to the target). Roughly twenty lines, no diffusion machinery.

*This is the decisive experiment for §2.1.* If K=5 WTA drops validation rotation
substantially below 43°, mean collapse is confirmed and the generative
investment is justified. If it does not move, the hypothesis is wrong and we
have saved weeks. Either outcome is publishable; run it against the same
matched-passes protocol as the other probes so it is comparable.

Report min-over-K *and* the mean-pose metric, so the number stays comparable to
every earlier probe.

**R2b — Generative head over the horizon (only if R2a fires).**
Flow matching or a small DiT on the pose-token sequence, whole horizon at once,
with geodesic/translation terms as *auxiliary* losses on top of the generative
objective — ObjectForesight's recipe, minus the parts we do not need. Their
loss weights (λ_R=2.0, λ_trans=20.0, λ_vel=0.5, λ_acc=0.1) are a sane starting
point rather than something to re-derive.

**R3 — Collapse the routing stack.**
`p_soft` becomes a continuous conditioning input (FiLM/AdaLN), not a hard
threshold router. One set of weights, trained end-to-end, unfreezing the trunk.
Keep the explicit ballistic predictor so the network only ever learns the
residual — this is WorldParticle's split and it is the reason our
non-penetration corrector works.

**R4 — Terminal-pose head (auxiliary).**
Predict the final resting pose and the rest-onset frame directly, alongside the
rollout. There is older but on-point evidence that predicting the final rest
state beats rolling out ~20 steps, "especially for complex rotation motion". Two
side benefits: it supervises the thing you actually *see* in the renders, and it
gives the stable-pose projection a learned target instead of a geometric search
— which would fix the `01703db2…` r4 regression, where the current geometric
tie-break picks the wrong direction.

### What to keep unchanged

- The sealed-test discipline. It is the reason the experimental record is worth anything.
- The deterministic non-penetration + stable-pose projection at inference (§2.5).
- The hull-based support margin in `support_polygon.py`. It is the field-standard criterion.
- E8's irreducible-spread measurement. It is our strongest single asset.

---

## 4. On the publication

The contribution is not "we beat SOTA on rotation". It is:

1. **A controlled study of why rotation plateaus in short-observation rigid
   prediction.** We have an ablation ladder that rules out capacity, loss metric,
   cohort weighting, training length, contact timing (with a perfect oracle),
   angular parameterisation and rotational symmetry — and then identifies the
   two mechanisms that survive. Very little work measures the target's own
   irreducible spread first (F1); that measurement is what turns "our model is
   bad" into "the objective is wrong".

2. **A negative result with a mechanism:** static stability cannot be learned as
   a loss term in this setting — six configurations, a 0.8–1.8° ceiling with 58°
   available, converging in 1–6 epochs — and the optimisation-barrier argument
   for why. It must be a projection.

The negative results are the asset here, not the embarrassment. What is missing
for a paper is R1 and R2a: without them, a reviewer will correctly say the
plateau was never tested against a proper rotation head or a distributional
objective.

---

## 5. Confidence and what I have not verified

| Claim | Confidence | Basis |
|---|---|---|
| Every rotation output in our code is a bounded residual | **High** | Read the code directly |
| SVD-in-training-graph is harmful | **High** | Published gradient analysis + our code |
| Mean collapse explains F2/F3 and the balance poses | **Medium-high** | Theory + our F1; untested on our data — R2a tests it |
| One conditioned model beats the routed stack | **Medium** | WorldParticle is deformables-only; rigid-body dynamics not in its scope |
| ObjectForesight's recipe transfers | **Medium** | Different data and task; the shape transfers, the numbers do not |

Papers I read in detail: ObjectForesight (2601.05237), WorldParticle
(2605.15305), the SVD gradient analysis (2604.05414). The rest — RigidBench,
Phys-Pose, the plausibility-refinement line, the terminal-state work — are from
search summaries and abstracts and should be read properly before being cited.

Nothing in this document has been implemented or measured.
