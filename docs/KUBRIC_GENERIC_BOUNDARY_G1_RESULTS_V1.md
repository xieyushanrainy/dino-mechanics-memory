# G1 — hierarchical multi-object scene adapter

## Experiment

The selected shared support denoiser was initialized exactly and fine-tuned with
two new contexts: a hierarchical encoder over every observed object point cloud
and a set encoder over analytic boundary tokens.  Training balanced future
object-contact and no-contact targets, retained the floor support losses, and
added an interaction-frame trajectory loss.  Validation plateaued at step 1,000
on local MPS (best balanced fixed-noise x0: 0.252410).

Evaluation used all 1,193 validation targets, 16 samples, seed 1042, nearest
support face, kinematic onset, four-vote consensus and plurality/lowest-score
fallback.  No oracle inference modes or sealed test targets were used.

## Matched rollout results

| Metric | shared floor | G1 scene | relative/absolute change |
|---|---:|---:|---:|
| best-of-16 COM RMSE | 0.69498 | 0.67515 | -2.85% |
| contact-frame COM RMSE | 0.84462 | 0.83742 | -0.85% |
| multi-neighbour best COM RMSE | 0.77409 | 0.72611 | -6.20% |
| multi-neighbour selected COM RMSE | 1.36360 | 1.32676 | -2.70% |
| selected rotation | 77.86 deg | 78.39 deg | +0.53 deg |
| selected COM RMSE | 1.35066 | 1.35515 | +0.33% |
| spike rate | 6.04% | 3.35% | -2.69 points |
| floor floating | 2.07% | 2.19% | +0.12 points |
| rest speed | 0.00238 | 0.00266 | +11.9% |
| consensus approved | 38 | 1 | -37 |
| zero-rest fallback | 1,010 | 1,116 | +106 |

## Interpretation and decision

The full-scene point cloud contains useful interaction signal: achievable COM
quality and multi-neighbour results improve, and temporal spikes fall sharply.
However, unrestricted joint fine-tuning drifts the proposal distribution away
from the kinematic-rest region learned by the selected floor model.  The
production selector then has almost no rest-voting samples, so the improved
candidate set does not translate into a better committed trajectory.

G1 therefore fails the promotion gate.  The next experiment must preserve the
floor/rest generator explicitly.  Train only a zero-initialized scene residual
path (plus its encoder), retain the original denoiser frozen, and gate the
residual toward predicted interaction cases.  Add teacher preservation on
non-contact episodes and proposal-stage rest consistency.  This tests whether
the useful COM/contact correction can be retained without erasing consensus.
