# Revised plan — attack mean collapse, structurally

Written 2026-10-04, replacing `EXECUTION_PLAN_RIGID_V3.md` stages 2–3 (both closed).
Goals, in the user's words: **(1) reduce rotation error, make the predicted rotation
closer to GT and more dramatic; (2) fix impossible resting poses.** Structural fixes
take priority over deterministic ones.

---

## 1. What the measurements say the defects actually are

Two probes this session changed the diagnosis. Neither needed training.

> **Note, 2026-10-05.** §0's original justification for preferring a structural
> change over a loss term rested on a gradient-consensus argument that E48
> retracted — and E49 then retracted E48's replacement measure as well, so no
> gradient statistic in this project currently supports an argument about which
> loss terms can train (`E49_SURVIVAL_SKEW_V1.md`). The structural case now rests
> on its own merits, and a weight sweep of stage 2 is back on the table. The
> chosen path — a turn-magnitude term inside training — is justified by §1.1's
> measured shrinkage and nothing else.

### 1.1 The model under-rotates, systematically (`e39`)

Turn magnitude from the observed pose, arm A, 208 validation episodes:

| | GT | pred | pred/GT |
|---|---|---|---|
| all 12 272 frames, mean | 55.37° | 29.95° | 0.541 |
| all frames, **std** | 48.38° | 21.56° | **0.446** |
| final frame, mean | 62.25° | 29.19° | **0.469** |
| most dramatic quartile (GT > 94°) | 141.68° | 48.90° | **0.345** |
| least dramatic quartile (GT < 21°) | 11.05° | 14.45° | **1.308** |

76% of episodes are under-rotated. Large turns are under-predicted, small turns are
*over*-predicted, and the predicted distribution is less than half as wide as the
truth. Everything is being shrunk toward ~25–30°. That is conditional-mean shrinkage,
not noise — **so a large part of the 40° error is systematic and correctable**, which
is a better prospect than the 0.1° ceilings the last two stages hit.

### 1.2 The two goals are NOT one problem (`e40`)

I hypothesised that averaging stable poses produces unstable ones, making both
symptoms one disease. Measured on the K=5 mixture over 165 resting episodes:

| | |
|---|---|
| chordal mean unstable | 76.4% |
| an individual head unstable | 79.3% |
| **averaging's contribution to instability** | **−2.9% (none)** |
| turn of the committed mean pose | 22.10° |
| turn of an individual head | 35.96° |
| **averaging's contribution to under-rotation** | **−13.85°, a 0.615× factor** |

So **half the hypothesis is refuted.** Averaging causes the under-rotation; it does
*not* cause the impossible poses — the modes are just as unstable as their mean. Worse,
only **52.7%** of episodes have even one stable head, so an oracle picking the best of
five would still leave ~47% with no stable option.

(That checkpoint is the weaker v2/99-object one, so its absolute 76–79% is not
comparable to arm A's 61%; the mean-vs-heads contrast is internally valid.)

### 1.3 The corrected diagnosis

| defect | cause | structural fix |
|---|---|---|
| not dramatic enough | mean collapse (0.615× from averaging alone) | output a **density**, read out the **mode**, never the mean |
| impossible resting poses | **not** averaging — nothing in training or readout ever required stability, and K samples do not cover the stable set | multiply a **physics prior** into the density and argmax over a **dense grid**, where stable poses are guaranteed present |

Two independent defects, one architecture. That is the plan.

---

## 2. What the literature says

The pathology has a name. Under a pointwise objective a deterministic regressor
converges to the conditional mean, which suppresses exactly the phase-varying
structure we want; deterministic models are known to produce flat predictions at long
horizons ([Motion Indeterminacy Diffusion, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Gu_Stochastic_Trajectory_Prediction_via_Motion_Indeterminacy_Diffusion_CVPR_2022_paper.pdf)).
On SO(3) specifically, the mean of two plausible poses is typically *not* a plausible
pose, which is the stated motivation for non-parametric densities over the rotation
manifold ([Implicit-PDF, ICML 2021](https://arxiv.org/abs/2106.05965)).

Options, with their fit to this problem:

| approach | reference | fit |
|---|---|---|
| **Implicit density on SO(3)**, scored per candidate, normalised on an equivolumetric grid, read out by argmax | [Implicit-PDF](https://arxiv.org/pdf/2106.05965) | **best fit** — stable poses are a discrete, object-dependent mode set, which is exactly what a non-parametric density handles. Uses HEALPix×Hopf grids; argmax is preferred to gradient ascent at inference |
| matrix Fisher | [NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/file/33cc2b872dfe481abef0f61af181dfcf-Paper.pdf) | closed-form, bounded gradients, convex NLL — but **unimodal**, so it cannot represent "face A or face B" |
| Rotation Laplace | [ICLR 2023](https://arxiv.org/pdf/2303.01743), [extension](https://arxiv.org/pdf/2305.10465) | more outlier-robust than Fisher, still unimodal |
| physics-guided generation of stable placements | [Physics-guided Diffusion](https://arxiv.org/html/2509.21664), [Stable Configurations](https://arxiv.org/pdf/2108.12062) | supports putting the physics in the **density**, not in a post-process |
| multimodal generative prediction of a dropped object's final resting configuration | [Multimodal Generative Models](https://arxiv.org/html/2101.04454) | nearly this exact task, solved generatively rather than by regression |
| SO(3)-equivariant features | [Vector Neurons](https://geometry.stanford.edu/lgl_2024/papers/vector_neuron/vector_neuron.pdf) | matches E33's finding that mean/attention pooling changes by **0.0000** under a 37° turn — the readout is orientation-blind by construction |

---

## 3. The proposal — a resting-pose density head

### 3.1 Scope it to one rotation per episode

The error and the headroom are both in the resting phase: post-onset error **49.28°**
versus **37.07°** during the bounce (`e37`), and stage C measured an oracle endpoint
worth **23.7°**. A level-5 HEALPix grid is 2.36M candidates, which is impossible for
59 frames and trivial for **one**. So the density head predicts the **resting pose
only**; the bounce keeps the existing deterministic trunk.

This also repairs the reason stage C failed: its oracle was worth 23.7° but its own
endpoint prediction cost 2.57°. The endpoint is precisely what this replaces.

### 3.2 The architecture

```
frozen arm A trunk ──> episode feature  f
                                        │
candidate rotation R ───────────────────┼──> score(f, R)      (small MLP, IPDF-style)
                                        │
                      log p(R) = score(f, R) + λ · log p_physics(R) − log Z
                      p_physics(R) ∝ exp(−seated_height(cloud, R) / T)
                      readout = argmax over an SO(3) grid     (NOT a mean)
```

- **Training**: InfoNCE over the GT resting pose against sampled negatives, the IPDF
  recipe. The trunk is **frozen**, so only a small head trains — this is what makes it
  affordable.
- **The physics prior is multiplied in, not applied afterwards.** `seated_height` already
  exists in `probes/settled_loss.py` and is cheap and vectorisable: COM height when the
  body is seated on the plane, whose minima are the statically stable faces. No convex
  hull needed per candidate, so tens of thousands of candidates cost nothing.
- **Plausibility becomes structural**: with λ > 0 the argmax cannot land on a pose the
  physics prior scores badly, so impossible resting poses are suppressed by the output
  space itself rather than repaired afterwards.

### 3.3 Why this is not each thing that already failed

| closed result | what it did | why this differs |
|---|---|---|
| E16 learned selection at 0.96× chance | learned to pick among K heads from features | the physics prior does the picking; learning only has to *rank within* the plausible set |
| E28/E31 physics selection beat chance but lost to averaging | reweighted **5–8 already-unstable heads** — e40 shows only 52.7% of episodes even contain a stable head | a dense grid **guarantees** stable candidates exist |
| k7 flow matching lost to mixture (50.76° vs 41.57°) | changed the **generator**, then still committed via chordal mean of samples | this changes the **readout**. The collapse was never in the generator |
| stage 2 settled loss: null | a learned penalty whose null has **no established mechanism** (both consensus measurements retracted 2026-10-05 — see `STAGE2_SETTLED_LOSS_RESULTS_V1.md` and `E49_SURVIVAL_SKEW_V1.md`) | a prior at readout is not learned at all, so it cannot fail the same way |
| stage 3 one-pose constraint: −0.04° | removed 0.43° of jitter | attacks the 49° error, not the 0.43° |

### 3.4 The metric question, stated honestly

If averaging minimises mean geodesic error, then a mode readout may make **mean error
worse**. That is in direct tension with goal (1), and I will not hide it behind a
chosen metric. The position I will defend:

- mean error **rewards hedging**, and e39 shows the hedge only turns **46.9%** as far
  as reality — it scores well while being a poor model of the physics;
- so report **mean, median, and accuracy within a threshold**, plus **turn-magnitude
  ratio** and **stability rate**, every time, and say which is being optimised;
- E28/E31's "physics loses to averaging" was measured under mean error alone, so it is
  evidence about that metric, not proof that committing is wrong.

If the mode readout improves magnitude and stability while costing mean error, that is
a result to report, not a failure to bury.

---

## 4. Gates and budget

Every step is gated on a cheap measurement before any training.

| step | what | cost | gate to proceed |
|---|---|---|---|
| **A** | physics-prior-only argmax, no learning: how good is "the most stable pose, ignoring the image"? | free | gives the floor the learned head must beat |
| **B** | re-read existing mixture results under the new metrics (median, acc@θ, magnitude) | free | tells us whether committing already wins on anything |
| **C** | micro-overfit the density head on ~8 episodes | minutes | if it cannot fit 8, the head is wrong |
| **D** | train the density head, frozen trunk, v3 rigid | ~1–3 h | beats step A's floor on held-out |
| **E** | repeat on Kubric | ~1 h | checks it is not an Objaverse artifact |

Sealed test split untouched throughout. Deterministic seated descent is retained only
as a **fallback** for whatever the structural fix leaves unstable, and is reported as a
trade (+0.22° for 61pp of plausibility), never as free.

## 5. What would make me stop

- Step A shows physics-only already matches the learned model → the task's resting pose
  is not image-predictable, and the honest thesis contribution is the distributional
  reframing plus that null, not a lower number.
- The density head cannot beat its own physics-only floor on held-out data → the
  learned part adds nothing; report the floor.
- Magnitude improves but error and stability both degrade → the mode readout is not a
  win; say so.
