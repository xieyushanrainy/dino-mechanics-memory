# Realistic candidate ranker R1b: sampling-seed robustness

## Method

Evaluate the frozen R1 ranker on the same 208 validation observations with
three independently generated 16-sample banks (seeds 1042, 17, and 2718).
No weights or thresholds are refit. Physics validity and rest gates remain
identical for the learned and baseline selectors.

## Three-seed macro average

| subset | selector | rotation | COM RMSE | invalid | rest event |
|---|---|---:|---:|---:|---:|
| all | physics | 55.29 deg | 0.21239 | 0.0% | 99.36% |
| all | learned | 54.30 deg | 0.20913 | 0.0% | 99.36% |
| floor | physics | 40.97 deg | 0.19861 | 0.0% | 100% |
| floor | learned | 40.43 deg | 0.19541 | 0.0% | 100% |
| box | physics | 69.62 deg | 0.22617 | 0.0% | 98.72% |
| box | learned | 68.17 deg | 0.22286 | 0.0% | 98.72% |

The learned ranker improves the three-seed mean by 1.00 deg rotation and
0.00326 COM overall. On boxes the gains are 1.45 deg and 0.00331 COM.

## Variance and decision

The improvement is not uniform: on seed 17, overall rotation worsens by
1.67 deg even though COM improves by 0.00171. On seed 2718, rotation improves
by 4.45 deg and COM by 0.00568. Therefore the observation-conditioned signal
is real in aggregate but too variable to replace the physics score outright.
The next experiment should blend learned likelihood with normalized physics
energy inside the admissible set.

The sealed test split remains unused.

## Artifact

- `runs/realistic_box_support_diffusion_v1/R1b_ranker_robustness.json`

