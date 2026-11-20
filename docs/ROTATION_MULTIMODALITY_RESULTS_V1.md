# The rotation plateau is mean collapse over a multimodal target

**Date:** 2026-09-14
**Runs:** `runs/stage2_results.tgz`, `stage3`, `stage4`; nulls computed locally
**Sealed test used:** no — train and validation splits throughout

---

## Claim

Validation rotation error sat at 43–45° through eight interventions. It is not a
capacity limit, an optimisation failure, or a metric artefact. **It is the
conditional mean of a genuinely multimodal target**, and the model was always
capable of better answers than the single one it was forced to commit to.

Four independent measurements establish this. Each is falsifiable, and each was
built with the specific artefact that could fake it already controlled for.

---

## 1. The target is multimodal (E8)

Pairing episodes that share a UID and environment, and binning by how similar the
two *observations* are, outcome divergence does not fall to zero as observations
converge. The intercept — the spread remaining between near-identical starts — is
**18.6°**. That is the floor no point predictor can beat on this observation
budget.

This measurement is the foundation and, as far as the 2024–26 literature scan
found, is rarely done. It is what turns "our model is bad" into "our objective is
wrong".

## 2. Letting the model give K answers recovers half the addressable error

Full rigid pool (1584 episodes), 16 passes each, seed 42, one shared trunk. The
K heads share the body MLP and split only the output projections, so K=8 adds
~8k parameters to 1.32M — capacity is controlled, and E11 separately found 4×
capacity made things *worse*.

| K | best-of-K | committed pose | spread | worst head |
|---|---|---|---|---|
| 1 | 42.32 | 42.32 | 0.0 | 42.3 |
| 2 | 39.04 | 44.92 | 33.1 | 55.4 |
| 3 | 34.72 | 44.87 | 36.7 | 63.1 |
| 5 | 32.22 | 45.80 | 42.2 | 74.5 |
| 8 | **30.34** | 47.49 | 51.4 | 90.3 |

Best-of-K falls monotonically. Against the 18.6° floor, K=8 recovers
**(42.32 − 30.34) / (42.32 − 18.6) = 51%** of the addressable error.

## 3. It is not the order-statistics artefact (the null control)

min-over-K is a biased statistic: keep the luckiest of K scattered guesses and
you beat one guess having learned nothing. The bias grows with spread, and spread
grows with K, so the table above could be entirely artefactual.

The null takes the trained **single-head** model, perturbs its one pose K ways at
a fixed magnitude, and takes the min — tracing best-of-K against spread under the
hypothesis that the heads carry diversity but no information.

| K | spread | best-of-K | null at that spread | margin |
|---|---|---|---|---|
| 2 | 33.1 | 39.04 | 51.00 | **+11.95** |
| 3 | 36.7 | 34.72 | 52.14 | **+17.42** |
| 5 | 42.2 | 32.22 | 54.09 | **+21.86** |
| 8 | 51.4 | 30.34 | 58.06 | **+27.72** |

Random diversity is **strictly harmful** — at K=8's 51° spread, five random
guesses that wide score 58.1°, worse than not guessing at all. The intuition that
scattering helps is wrong here because SO(3) has three rotational degrees of
freedom: a random rotation almost never points along the error direction, so
magnitudes compose instead of cancelling.

The margin **grows with K**, which is the opposite of what hedging produces. The
spread is structured, not wide.

*(This also retires a worry raised from the per-head profile: the heads span
30–90° at K=8, which looks like "one good head and seven bad ones". Per-head
error is a mean over all episodes, so a head specialising on one eighth of them
scores badly on average even when excellent on its share. The null is what
separates the two readings, and it says specialisation.)*

## 4. Head choice is independent of the observation (E16)

If the heads were partitioning *input space* rather than covering *outcomes*, the
fix would be better conditioning, not a generative model. Pairing episodes as in
E8 and asking whether they select the same head:

| observation gap | pairs | different head | vs chance | outcome gap |
|---|---|---|---|---|
| 0.00–0.25 | 126 | 0.754 | **0.96×** | 16.9° |
| 0.25–0.50 | 65 | 0.785 | **1.00×** | 20.9° |
| 0.50–1.00 | 315 | 0.762 | **0.97×** | 40.7° |
| 1.00–2.00 | 1618 | 0.773 | **0.98×** | 60.4° |
| 2.00–4.00 | 3069 | 0.791 | **1.00×** | 91.7° |
| 4.00–inf | 1079 | 0.777 | **0.99×** | 117.0° |

Chance is 0.788 (five heads used at 25/27/26/11/13%). Head choice sits at chance
in **every** bin, flat, while the outcome gap climbs steeply. Outcomes depend on
the observation; which head wins does not.

**This is outcome multimodality, not input routing.**

---

## The other direction: averaging reproduces the plateau

The same heads, averaged into one committed pose, get monotonically *worse* as K
grows: 42.32 → 44.92 → 44.87 → 45.80 → 47.49.

Five good answers, averaged, are worse than one. That is the mean-collapse
signature stated as directly as the data can state it, and it is the same bug as
the impossible-balance resting poses: the average of "topples left" and "topples
right" is "balanced on edge".

---

## Stage 3 — a prediction registered in advance, and confirmed

Recorded in `R1_ABSOLUTE_POSE_HEAD_ANALYSIS_V1.md` before the run: a direct 9D
head should **lose** under a point objective and **not lose** under best-of-K,
because squared Frobenius on an unconstrained matrix has `E[R]` as its exact
minimiser — making it the purest possible mean-estimator.

Both arms on one shared matrix-space objective, so the only difference is the head:

| | K=1 | K=5 (best-of-5) |
|---|---|---|
| kabsch | 46.87 | 40.62 |
| direct9d | 56.79 | **37.48** |
| direct9d advantage | **−9.92** | **+3.14** |

The sign flips, as predicted.

### Stage 3 against its own null

direct9d_K5's heads sit 115.7° apart with the worst at 140°, which looked like it
might be winning purely by flinging answers across rotation space. The null,
computed from Stage 3's *own* control (46.87, matrix loss) rather than borrowed
from Stage 2, says otherwise:

| cell | spread | best-of-5 | null at that spread | margin |
|---|---|---|---|---|
| kabsch_K5 | 65.1 | 40.62 | 67.37 | **+26.75** |
| direct9d_K5 | 115.7 | 37.48 | 97.69 | **+60.21** |

Random scatter 115.7° wide scores 97.7°. direct9d scores 37.5° — a 60° margin,
the largest in the study. The width is structure, not hedging.

This makes the direct 9D head the one the evidence *selects* for Stage 5, not
merely one it permits.

One caveat remains: kabsch under the matrix loss scores 46.87 against
42.32 under geodesic, so **Stage 3 numbers are not comparable to Stage 2's** —
the shared objective costs kabsch ~4.5°, which is the price of a fair comparison.

---

## Stage 4 — a clean negative

Contact tokens looked like a small win on seed 42 (+0.558°). On seed 123 the
effect **reverses**: 43.60 off vs 43.74 on, −0.14°. It was noise, consistent with
this project's history of ±0.3° swings. Nine GPU-hours well spent.

---

## What this does NOT establish

**Best-of-K is not a predictor.** It needs the ground truth to choose the head.

E17 tested every way of collapsing K poses into one without the target — chordal
mean, medoid, geodesic median, the model's own confidence — and **none beat the
single-head baseline**:

| estimator | degrees | vs control (45.67) |
|---|---|---|
| best-of-K (oracle) | 36.79 | +8.88 |
| chordal mean | 47.96 | −2.29 |
| geodesic median | 49.22 | −3.55 |
| medoid | 50.54 | −4.87 |
| confidence pick | 55.65 | −9.98 |

The model's own confidence is the *worst* estimator — anti-informative about
which of its answers to trust. Combined with §4, no learned selector can work
either: head choice carries no information about the observation.

**So the deliverable is a distribution, not a better point estimate.** Point
error must stop being the headline metric; the contribution is modelling
`p(rotation | observation)`, which is also what the renders need — a resting pose
that is *plausible* rather than averaged between two plausible ones.

---

## Reproduction

```
csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/run_all_stages.csh
# then, per K, the null that makes best-of-K interpretable:
python -m experiments.rotation_rigid_prior_twopass_v1.probes.e15_null_control \
  --heads <K> --checkpoint runs/stage2/cells/K1/checkpoints/resume_K1_N1584_kabsch_geodesic.pt \
  --output runs/stage2/cells/null_K<K>.json ...
python experiments/.../lab/summarise_mixture_head.py <cell>/results.json --null <null>
```

Known issue: the bundling step in `run_all_stages.csh` places `--exclude='*.pt'`
after the path, where tar ignores it, so result bundles carry checkpoints and run
to ~74 MB. Harmless — and it is why these nulls could be computed locally — but
the flag belongs before the path.
