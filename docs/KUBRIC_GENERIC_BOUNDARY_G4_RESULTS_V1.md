# G4 — predicted per-frame object-contact plan

## Experiment

G4 added a per-frame contact head to G3.  The head reads only observed target and
neighbour point clouds plus the causal target trunk condition; floor support-plan
features are zeroed before contact prediction.  Predicted contact probabilities
gate the residual and are concatenated to its frame-wise geometry.  Future
contact labels supervise the head during training but never enter inference.

Training plateaued at step 7,000.  The retained step-5,000 checkpoint achieved
17.9% frame-contact precision and 66.6% recall on validation, compared with an
11.7% positive frame base rate.  Thus observed multi-object geometry contains
some deployable contact-timing signal, but it is noisy.

## Matched rollout result

| Metric | shared floor | G2 protected | G4 contact timing |
|---|---:|---:|---:|
| selected COM RMSE | 1.35066 | 1.32846 | 1.36727 |
| best-of-16 COM RMSE | 0.69498 | 0.67509 | 0.67650 |
| contact-frame COM RMSE | 0.84462 | 0.83865 | 0.84422 |
| multi-neighbour selected COM RMSE | 1.36360 | 1.31726 | 1.33471 |
| selected rotation | 77.86 deg | 78.55 deg | 78.01 deg |
| spike rate | 6.04% | 5.28% | 4.19% |
| floor floating | 2.07% | 2.18% | 2.26% |
| consensus approved | 38 | 24 | 8 |

## Interpretation and decision

The learned timing latent improves candidate diversity and suppresses spikes but
is not accurate enough to control trajectory corrections.  False or mistimed
contact probabilities again damage rest consensus, and selected trajectories
are worse than both G2 and the original floor model.  G4 fails promotion.

G2 remains the leading extension.  Its remaining regressions are rotation,
clearance/floating and partial consensus drift.  The next experiment restricts
the G2 residual to the two tangential COM channels, leaving rotational increments
and floor-clearance latent under the frozen selected model.
