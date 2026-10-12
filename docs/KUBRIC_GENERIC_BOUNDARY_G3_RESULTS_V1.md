# G3 — frame-aligned temporal scene geometry

## Experiment

G3 retained G2's frozen floor generator, gate and preservation losses, but
expanded every observed object point with its relative observed velocity for
each future step.  A hierarchical point/object attention pool produced a
frame-aligned context for the temporal residual.  It plateaued at step 1,000;
the preservation-aware objective (0.254911) was effectively tied with G2
(0.254917).

The same full deployable seed-1042, 16-sample evaluation was used.  The temporal
model was also substantially slower because scene geometry was recomputed at
every diffusion step.

## Comparison with G2

| Metric | G2 global residual | G3 temporal geometry | change |
|---|---:|---:|---:|
| selected COM RMSE | 1.32846 | 1.33936 | +0.82% |
| best-of-16 COM RMSE | 0.67509 | 0.67851 | +0.51% |
| contact-frame COM RMSE | 0.83865 | 0.83791 | -0.09% |
| multi-neighbour selected COM RMSE | 1.31726 | 1.35440 | +2.82% |
| selected rotation | 78.55 deg | 78.43 deg | -0.13 deg |
| spike rate | 5.28% | 5.36% | +0.08 points |
| rest speed | 0.002404 | 0.002624 | +9.2% |
| consensus approved | 24 | 25 | +1 |

## Interpretation and decision

Constant-velocity point extrapolation is not a sufficiently accurate contact
model.  It provides a negligible contact-frame gain while worsening the more
important selected and multi-neighbour results and increasing inference cost.
G3 fails its promotion gate; G2 remains the leading extension.

The next iteration should make contact timing an explicit learned latent rather
than expecting generic temporal attention to discover it implicitly.  Predict a
per-frame object-contact probability from observed multi-object clouds, supervise
it with the audit-only future contact mask during training, and feed the
*predicted* probabilities into the residual at both training and inference.
No future contact label may enter inference.
