# Stage 5 — generative pose head (R2b): design

**Date:** 2026-09-14
**Gate status:** PASSED. Stage 2 gave a dose-response clearing the jitter null by
a margin that grows with K; Stage 3 confirmed the registered head × objective
interaction. Both conditions in `EXPERIMENT_PLAN_V2.md` §Stage 5 are met.
**Status:** SUPERSEDED by `STAGE5_RESULTS_V1.md` (2026-09-16). Kept as the
record of what was predicted before the run, because the predictions registered
in §Metrics are what make the outcome interpretable. Scorecard:

| registered prediction | outcome |
|---|---|
| min-over-8 at or below 30.3, clearing its null | **missed** — 33.03, though it clears the null by +19.57 |
| committed pose stays 42–48 | **held** — 42.86 |
| predicted spread converges toward 18.6, not 51 | **missed** — ~40, and uncorrelated with true uncertainty |
| pre-projection plausibility beats the point model | **not measured** — the run was stopped once calibration failed |

Three of four registered predictions were wrong, which is the point of
registering them.

---

## What this must deliver, and what it must not be judged on

`ROTATION_MULTIMODALITY_RESULTS_V1.md` closes with a hard constraint that shapes
every choice below:

* the target is multimodal with an 18.6° irreducible spread (E8);
* which mode occurs is **independent of the observation** (E16, 0.96× chance);
* therefore **no selector — learned or geometric — can pick the right mode**
  (E17: every collapse rule loses to the single-head baseline; the model's own
  confidence is the worst of them).

So Stage 5 is **not** an attempt to lower point error. A generative head cannot
beat 18.6° as a point predictor, and dressing a sampler's oracle score up as a
headline number would repeat exactly the mistake the null control exists to
catch.

**The deliverable is a calibrated distribution.** Concretely, three things a
point model cannot do:

1. **Sample plausible outcomes.** Every sample is a pose a rigid body could
   actually hold — no averaged-between-modes edge balances. This is what the
   renders need and what the stable-pose projection has been patching by hand.
2. **Report calibrated uncertainty.** The predicted spread should match the true
   spread: ~18.6° where outcomes genuinely diverge, tight where they do not.
3. **Support a decision.** "Where will it come to rest?" answered as a
   distribution over resting poses, not one pose.

---

## Architecture

Flow matching on the pose-token sequence, conditioned on the existing trunk.
Reusing rather than replacing is deliberate: the trunk, boundary graph and
provisional pose are all evidence-backed, and Stage 3 showed the objective — not
the trunk — is what binds.

```
  two frames ──► frozen* physical trunk ──► pooled features h [B,T,D]
                 (+ boundary graph, provisional pose: unchanged)
                                │
                                ▼  conditioning (AdaLN-Zero)
     noise  ──►  flow-matching transformer over the WHOLE horizon
                 pose tokens: [com (3), rotation (9D raw)] per frame
                                │
                                ▼
                   N samples ──► SVD-project each to SO(3)
                                ▼
                 deterministic non-penetration ∘ stable-pose projection
                 (applied PER SAMPLE, at inference, as it already is)
```

\* Frozen at first, then unfrozen as a second arm. Stage 3's kabsch_K1 (46.87 on
the matrix objective) is the point estimate to beat under the *committed*-pose
metric, and the frozen/unfrozen pair says whether the trunk is limiting.

### Choices, and why

**Flow matching, not diffusion.** Fewer sampling steps for equivalent quality,
one fewer schedule to tune, and a simpler objective. ObjectForesight used a
v-parameterised DiT and reported gradient dilution at long horizons; flow
matching sidesteps the SNR-weighting question entirely. Revisit only if samples
are poor.

**Whole horizon at once**, not autoregressive. ObjectForesight found the
autoregressive baseline had a better short-horizon slope but worse overall
stability. Our errors concentrate post-contact, so long-horizon coherence is
what matters.

**Raw 9D rotation in the token, SVD only at sampling.** Directly supported:
Stage 3 showed the direct head *wins* once the objective stops demanding a mean
(+3.14° at K=5), and the training-graph SVD pathology is documented in
arXiv 2604.05414. A generative objective is precisely the non-mean objective that
makes this head the right one.

**Auxiliary losses on the sample**, at ObjectForesight's weights as a starting
point: geodesic λ_R=2.0, translation λ_trans=20.0, SE(3) velocity λ_vel=0.5,
acceleration λ_acc=0.1. These stabilise early training; they must stay
*auxiliary*, because a strong geodesic term on the mean sample would reintroduce
mean collapse through the back door.

**Projection stays deterministic and per-sample.** §2.5 of the revamp doc: the
field applies plausibility as refinement (SporeAgent, Phys-Pose, differentiable
simulation refinement), and our own six-config sweep hit a 0.8–1.8° optimisation
barrier trying to learn it. Not revisited.

---

## Metrics — the part most likely to be got wrong

Point error alone cannot be the headline. Report all four, always together:

| metric | what it catches |
|---|---|
| **min-over-N** (N=8) | sample quality. Comparable to Stage 2's best-of-K. **Needs the jitter null at matched spread, every time.** |
| **committed pose** (chordal mean of samples) | mean collapse. Should stay near 42–47; a *drop* here would be suspicious, not good. |
| **calibration** — predicted spread vs E8's 18.6°, and coverage of the truth by the N-sample set | hedging. A sampler that fixes min-over-N by widening is caught here and nowhere else. |
| **plausibility** — fraction of samples with negative hull margin (`support_polygon.py`), *before* projection | whether the model learned physics or is leaning on the deterministic patch. |

The fourth is the one that makes this a contribution rather than a benchmark
entry. If pre-projection plausibility rises materially, the model has learned
something the point model could not represent — independent of any error number.

**Registered predictions**, so the run can falsify them:

* min-over-8 lands **at or below 30.3°** (Stage 2's K=8), and clears its null.
* committed pose stays in **42–48°**. It should not improve.
* predicted spread converges toward **18.6°**, not toward 51° (Stage 2's K=8
  spread). *Matching K=8's spread would mean we rebuilt the hedge in a more
  expensive form.*
* pre-projection plausibility **beats the point model's**.

If min-over-8 improves while spread heads for 50°, that is the hedging failure
and the result is negative regardless of the error number.

---

## Staging

| step | what | cost | gate |
|---|---|---|---|
| 5a | Flow-matching head, frozen trunk, N=8, horizon 59 | ~1 day build, ~6 GPU-h | samples are valid rotations; min-over-8 beats 42.32 |
| 5b | Null + calibration + plausibility on 5a | ~1 GPU-h | min-over-8 clears the null; spread not diverging |
| 5c | Unfreeze the trunk | ~8 GPU-h | does the trunk bind? |
| 5d | Sample count sweep N ∈ {1,4,8,16,32} | ~2 GPU-h (sampling only) | dose-response in N, as K gave in Stage 2 |
| 5e | Render a test cohort through the viewer, as with the stable-pose comparison | ~2 h | do the samples *look* like plausible outcomes? |

**5b gates 5c.** If 5a's gain does not clear the null, stop — that is the honest
negative, and Stages 1–4 already stand as a complete diagnosis without it.

5e matters more than it looks. The impossible-balance poses were found by
*rendering*, not by any metric, and the support-margin surrogate that hid them
looked healthy right up until the video was watched.

---

## Risks

**Hedging.** The failure this design is most exposed to, and the whole reason
calibration is a first-class metric rather than an afterthought.

**Sampling cost at evaluation.** N=8 samples × 59 frames × flow steps, over 128
validation episodes, every checkpoint. Budget for it or evaluate the
distributional metrics on a fixed subset at fewer checkpoints.

**Auxiliary losses reintroducing the mean.** λ_R=2.0 is a starting point, not a
setting. If the committed pose starts *improving* and spread collapses, the
auxiliaries are dominating and the model is regressing to a point predictor —
lower them.

**Trunk mismatch.** The trunk was trained to produce one pose. Its features may
not carry the information needed to distinguish modes. 5c tests this; if
unfreezing helps a lot, the trunk was the limit and the conditioning needs
rethinking.

---

## What a paper would say

The contribution is the diagnosis plus a constructive response:

1. a measurement chain establishing the plateau as mean collapse over a
   multimodal target — with the target's own irreducible spread measured first,
   and the order-statistics artefact controlled by a matched-spread null;
2. a registered, confirmed prediction about the head × objective interaction;
3. two negative results with mechanisms — static stability cannot be learned as
   a loss term (0.8–1.8° ceiling across six configs), and no selector can choose
   among modes when mode choice is observation-independent;
4. a generative head evaluated **distributionally**, reporting calibration and
   physical plausibility rather than only a point error.

Point 3 is the part reviewers will find unusual, and it is load-bearing: it is
why (4) is evaluated the way it is.
