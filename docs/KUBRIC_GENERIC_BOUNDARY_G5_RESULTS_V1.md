# G5 — protected tangential multi-object residual

## Experiment

G5 returns to G2's efficient global multi-object point-cloud encoder but masks
the learned correction to channels 3–4: the two tangential COM increments.
Rotation increments and the nonnegative floor-clearance latent remain direct
outputs of the frozen selected floor model.  A unit intervention test verifies
that even a deliberately nonzero residual cannot directly alter those channels.

Training plateaued at step 500.  Four complete 1,193-episode validation runs
used seeds 7, 99, 1042 and 2026, 16 samples, nearest support face, kinematic
onset and consensus/plurality selection.

## Four-seed mean result

| Metric | shared floor | G5 | change |
|---|---:|---:|---:|
| selected COM RMSE | 1.34882 | 1.33349 | -1.14% |
| contact selected COM RMSE | 1.26926 | 1.25931 | -0.78% |
| no-contact selected COM RMSE | 1.41113 | 1.39160 | -1.39% |
| multi-neighbour selected COM RMSE | 1.33929 | 1.32543 | -1.03% |
| best-of-16 COM RMSE | 0.69545 | 0.68076 | -2.11% |
| contact-frame COM RMSE | 0.83514 | 0.82837 | -0.81% |
| selected rotation | 77.554 deg | 77.636 deg | +0.082 deg |
| multi-neighbour interaction rotation | 50.363 deg | 50.089 deg | -0.274 deg |
| spike rate | 5.60% | 5.36% | -0.23 points |
| floor floating | 2.196% | 2.285% | +0.088 points |
| normalized rest speed | 0.002215 | 0.002394 | +0.000179 |
| consensus approved episodes | 33.50 | 37.75 | +4.25 |

Every seed improves overall selected COM.  Three of four improve the small
multi-neighbour selected-COM panel; seed 7 regresses there, while the four-seed
mean improves 1.03%.  Rotation is effectively unchanged and consensus is
preserved or improved.

## Decision

G5 is the current best generic-boundary/multi-object extension.  It improves the
intended interaction-sensitive translation metrics without the rotation and
consensus damage of G1–G4.  The small rest/floating regression appears to be a
selector effect caused by tangential motion continuing after predicted support.

Run one final constrained refinement: when the conditioned support plan predicts
a rest event, permit the residual only before its predicted onset.  This uses the
same deployable inferred support plan already consumed by the selected model; it
adds no oracle inference input or external projection.
