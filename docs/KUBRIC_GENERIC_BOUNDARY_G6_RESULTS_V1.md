# G6 — support-onset-masked tangential residual

## Experiment

G6 modifies G5 only by setting its tangential correction to exactly zero at and
after the support onset supplied by the model's existing conditioned support
plan.  No oracle inference input or projection is added.  An intervention test
verifies that pre-onset tangential channels can change while post-onset channels
remain exactly equal to the frozen floor generator.

Training plateaued at step 500.  Because the purpose was narrowly to remove the
small G5 rest/floating regression, the first full rollout comparison used seed
1042 and was evaluated directly against G5.

## Seed-1042 comparison

| Metric | G5 | G6 | preferred |
|---|---:|---:|---|
| selected COM RMSE | 1.33161 | 1.33065 | G6, marginal |
| contact selected COM RMSE | 1.25725 | 1.25802 | G5 |
| contact-frame COM RMSE | 0.83305 | 0.83491 | G5 |
| multi-neighbour selected COM RMSE | 1.31874 | 1.31832 | G6, marginal |
| selected rotation | 77.992 deg | 77.976 deg | G6, marginal |
| floor floating | 2.122% | 2.110% | G6, marginal |
| normalized rest speed | 0.002352 | 0.002376 | G5 |
| approved episodes | 37 | 36 | G5 |

## Decision

G6 does not clearly improve the targeted rest behavior and slightly degrades the
contact-specific translation metrics.  The added hard timing dependency is not
justified.  Reject G6 and retain G5 as the selected multi-object extension.
