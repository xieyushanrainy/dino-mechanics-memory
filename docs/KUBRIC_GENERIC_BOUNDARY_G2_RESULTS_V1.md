# G2 — protected gated multi-object residual

## Experiment

G2 freezes the selected shared floor/support generator and learns a separate
zero-initialized temporal residual from the multi-object point-cloud and plane
contexts.  A learned interaction gate scales that residual.  Null-plan proposal
outputs are distilled to the frozen generator for every target, while
no-object-contact conditioned outputs receive an additional preservation loss.

The model plateaued at step 1,000 on local MPS.  Its fixed-noise null-proposal
drift was 0.000137, versus balanced x0 error 0.254781.  Evaluation used the full
1,193-target validation split with the same deployable 16-sample protocol and
seed as G1.

## Matched rollout results

| Metric | shared floor | G2 protected | change |
|---|---:|---:|---:|
| selected COM RMSE | 1.35066 | 1.32846 | -1.64% |
| contact selected COM RMSE | 1.26726 | 1.25448 | -1.01% |
| no-contact selected COM RMSE | 1.41599 | 1.38640 | -2.09% |
| multi-neighbour selected COM RMSE | 1.36360 | 1.31726 | -3.40% |
| best-of-16 COM RMSE | 0.69498 | 0.67509 | -2.86% |
| contact-frame COM RMSE | 0.84462 | 0.83865 | -0.71% |
| selected rotation | 77.86 deg | 78.55 deg | +0.69 deg |
| spike rate | 6.04% | 5.28% | -0.76 points |
| floor floating | 2.07% | 2.18% | +0.12 points |
| rest speed | 0.002378 | 0.002404 | +1.1% |
| consensus approved | 38 | 24 | -14 |
| zero-rest fallback | 1,010 | 1,046 | +36 |

## Interpretation and decision

Protecting the floor generator retains nearly all proposal/rest behavior while
converting the multi-object context into consistent COM gains.  This is a clear
improvement over unrestricted G1, whose approvals collapsed from 38 to 1.
Nevertheless, G2 is not the final promotion candidate: rotation regresses
slightly and a global scene vector cannot express which neighbour is close at
which future step.

Proceed to a temporal-geometry residual.  Extrapolate every observed object
point cloud using observed velocity, pool target-relative neighbour geometry per
future frame, and inject it into the residual at matching trajectory steps.  The
frozen base, null-proposal preservation, interaction gate, and all floor losses
remain unchanged.
