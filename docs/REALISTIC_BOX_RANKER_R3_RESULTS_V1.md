# Realistic candidate ranker R3: integrated physics trust region

## Problem found during integration

The R2 50/50 physics-likelihood blend improved rotation and COM in the saved
candidate bank, but the full rollout evaluator showed spike regression:
15.87% to 19.71% overall and 12.50% to 19.23% on box episodes. Validity,
floating, and rest speed did not regress, but this is not an acceptable silent
trade.

## Change

Integrate the ranker into the ordinary deployable evaluator and restrict it to
a physics trust region. A candidate is rankable only when:

1. it is non-penetrating and chart-feasible;
2. it contains a detected rest event;
3. its standardized physics energy is within a fixed margin of the physics
   winner.

Rejected/low-consensus episodes retain the original physics plurality or
zero-rest fallback. Margins 0.25, 0.10, and 0.05 were evaluated; 0.05 is
selected because it preserves the baseline spike rate exactly on the tuning
bank.

## Integrated validation result (seed 1042)

| metric | physics selector | ranker, alpha 0.5, margin 0.05 |
|---|---:|---:|
| selected rotation | 55.12 deg | 55.01 deg |
| selected COM RMSE | 0.21439 | 0.21117 |
| invalid | 0.0% | 0.0% |
| floating | 0.186% | 0.203% |
| rest speed | 0.00879 | 0.00865 |
| spike | 15.87% | 15.87% |

For the box half, rotation changes from 69.35 to 69.58 deg, COM improves from
0.22843 to 0.22629, invalid/floating remain zero, and spike remains exactly
12.50%. The gain is mainly floor rotation/COM and box COM, not box rotation.

## Three-seed bank check

The trust-region selector changes only 25--30 of 208 choices per seed. Across
seeds 1042, 17, and 2718, macro-average rotation improves from 55.29 to
54.97 deg and COM from 0.21239 to 0.21024. Seed 17 still regresses rotation by
0.32 deg; the effect remains sampling-sensitive.

## Decision

Use the integrated ranker only with `--ranker-alpha 0.5` and
`--ranker-physics-margin 0.05`. This is a conservative incremental gain with
no spike, validity, penetration, or rest regression on the tuning rollout.
The pure learned ranker and unconstrained blend are research ablations, not the
recommended production selector.

No oracle future information or deterministic trajectory projection is used.
The sealed test split remains unused.

## Artifact

- `runs/realistic_box_support_diffusion_v1/R3_trust_region_margin005_eval.json`

