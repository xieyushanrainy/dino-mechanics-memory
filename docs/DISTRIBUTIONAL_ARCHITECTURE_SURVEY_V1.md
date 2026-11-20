# Architectures for a multimodal target: what the field actually uses

**Date:** 2026-09-30
**Question:** for a dataset where one observation admits several valid futures,
what model structure is standard?
**Answer:** a two-stage Multiple Choice Learning architecture — K hypothesis heads
trained with an annealed winner-take-all loss, then a **density readout** that
turns those hypotheses into a weighted mixture. Not diffusion.

**This corrects a conclusion of ours.** E17 concluded that no rule can pick a
single pose from K hypotheses, and I read that as "no selector can work, so the
mixture is diagnostic only". The first half is right and the second half is wrong:
the literature does not select a pose, it **weights all of them**, and our E17
result is a documented pathology with named fixes.

---

## 1. The structure

```
  observation
      │
      ▼
  shared trunk
      │
      ├── hypothesis head 1 ──┐
      ├── hypothesis head 2 ──┤   trained with annealed / evolving WTA
      ├── ...                 ├─► K hypotheses
      └── hypothesis head K ──┘
                              │
                              ▼
                  STAGE 2 — density readout
          soft assignment / EM responsibilities / Voronoi kernels
                              │
                              ▼
              weighted mixture  p(outcome | observation)
                              │
                              ▼
          evaluated as a DENSITY (NLL, calibration), not a point
```

Stage 1 is what we already built in E15. **Stage 2 is what we are missing**, and
it is precisely what E17 went looking for and did not find, because it was looking
for a single pose rather than a set of weights.

---

## 2. The four results that matter

**Voronoi-WTA — the theoretical foundation.**
*Winner-takes-all learners are geometry-aware conditional density estimators*,
Letzelter et al., ICML 2024 ([arXiv 2406.04706](https://arxiv.org/abs/2406.04706),
[code](https://github.com/Victorletzelter/VoronoiWTA)).

Establishes that a trained WTA model's hypotheses form a **centroidal Voronoi
tessellation** of the conditional distribution — they quantise its shape
optimally, concentrating resolution where the density is high. So a WTA mixture
*already is* a density estimator; the missing step is reading it as one. Their
construction places a kernel on each hypothesis, **truncated to its own Voronoi
cell**, and proves lower quantisation error than fixed-grid methods.

This is the direct answer to E17. Our five heads are not five candidate answers to
choose between; they are five Voronoi centroids of the outcome distribution, and
the correct output is a kernel density built on them.

**Annealed WTA — fixes the training pathologies.**
*Annealed Winner-Takes-All for Motion Forecasting*, Xu, Letzelter et al., ICRA 2025
([arXiv 2409.11172](https://arxiv.org/abs/2409.11172),
[code](https://github.com/valeoai/MF_aWTA)).

WTA is initialisation-sensitive and unstable — exactly why we needed a relaxed
variant with ε=0.05 and a spread guard. aWTA anneals a temperature instead, and
reports that it **removes the need for post-selection** and **drastically reduces
the number of hypotheses required**. Our fixed-ε relaxation is the crude version
of this; the temperature schedule is a drop-in replacement for any model already
trained with WTA.

**EWTA plus a fitting stage — the two-stage original.**
Makansi et al., CVPR 2019 ([arXiv 1906.03631](https://arxiv.org/abs/1906.03631)).

Stage 1 trains hypotheses with *evolving* WTA: begin with k = M winners updated
and anneal k down to 1, so a hypothesis bound to one mode is progressively
released to find its own. Stage 2 fits a mixture by predicting **soft assignments
of hypotheses to components**. This is the canonical architecture for exactly our
problem shape, and it names mode collapse as the thing it exists to avoid.

**Linking WTA back to GMMs — our E17 result, documented.**
[arXiv 2606.26424](https://arxiv.org/abs/2606.26424), June 2026.

Identifies a *modelling–training mismatch*: forecasters are specified as
conditional Gaussian mixtures but trained with WTA, whose hard nearest-mode
assignment yields **uninformative mode probabilities** — over-segmenting the
space, ignoring relatedness between nearby modes, and unstable under small
perturbations.

That is E17, stated as a known pathology. Our finding that the model's own
confidence was the *worst* of all estimators (55.65° against a 45.67° baseline) is
the expected symptom. Their fixes are post-hoc and cheap:
1. test-time **posterior-weighted merging** of nearby candidates;
2. a **one-step EM update** replacing hard labels with soft responsibilities, so
   probability mass is shared across neighbouring modes.

---

## 3. Why this and not diffusion

| | two-stage WTA mixture | diffusion / flow matching |
|---|---|---|
| our measured result | **30.34°** best-of-8 | 33.03° |
| calibration | untested (stage 2 not built) | **+0.057** — failed |
| data needed | works at our scale | PhysiFormer used **100,000+** trajectories |
| what we already have | stage 1, trained | a negative result |
| cost of the next step | a readout head | a rebuild |

Our own Stage 5 measured flow matching **losing** to a twenty-line mixture, and
its uncertainty was uncorrelated with the truth. Kubric makes the generative case
worse rather than better: 7 instances per asset against our 16, and E19/E20 traced
the calibration failure precisely to each conditioning being seen once.

Diffusion is the right tool at PhysiFormer's data scale. At 1,000 scenes the
literature's own answer is annealed WTA with few hypotheses.

---

## 4. What E16 does and does not forbid

Worth being exact, because this is where I previously overreached.

E16 measured that **which** head wins is independent of the observation (0.96×
chance). That forbids one thing: predicting *which* mode will occur. No function of
the observation can do it.

It does **not** forbid predicting *that there are two modes and how likely each
is*. "Topples left 50%, right 50%" is a perfectly learnable and useful output, and
it is consistent with every measurement we have. E17 asked for a single pose and
correctly found none; the mixture's value is as a distribution, which we never
evaluated because we had no stage 2.

---

## 5. Concrete recommendation

**Keep stage 1**, which exists and works (E15: best-of-8 at 30.34°, clearing a
matched-spread null by 27.72°).

**Add stage 2.** Cheapest first:
1. **Posterior-weighted merging + one-step EM** on the existing trained
   checkpoints. Post-hoc, no retraining, hours not weeks. Gives calibrated mode
   weights where our confidence head gave anti-correlated ones.
2. **Voronoi-WTA readout** — kernel per hypothesis truncated to its cell — to get
   a proper density and hence an NLL.

**Swap relaxed-ε WTA for aWTA** when next retraining. A temperature schedule
replacing our fixed ε=0.05, reported to need fewer hypotheses and to remove
post-selection. Reference implementation available.

**Change the headline metric.** Report NLL and calibration alongside best-of-K,
and stop reporting a committed-pose error as if it were the goal. On a genuinely
multimodal target the committed pose *should* sit near the conditional mean; we
measured it doing exactly that (42.32 → 47.49 as K grows) and read it as a failure
when it is the expected behaviour of a correct model.

---

## 6. What this changes about the thesis

The three negatives stand, but one is re-scoped:

* stability cannot be learned as a loss term — **unchanged**
* which mode occurs cannot be predicted — **unchanged**, and now supported by
  theory rather than only measurement
* ~~no selector can work, so the mixture is diagnostic only~~ → **the mixture is a
  density estimator whose readout we had not built.** E17 tested single-pose
  extraction and correctly found nothing; that is the wrong target, and the field
  has settled on weighting rather than selecting.

That is a better story: a measurement chain that identifies mean collapse, a
mixture that demonstrably escapes it, and a principled density readout — rather
than a negative result plus an oracle number we could not ship.
