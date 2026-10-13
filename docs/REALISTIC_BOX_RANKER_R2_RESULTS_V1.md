# Realistic candidate ranker R2: physics-likelihood blend

## Motivation

R1's learned energy improved the three-seed mean but regressed rotation on one
candidate draw. R2 keeps physics as both a hard admissibility constraint and a
soft ranking signal.

## Method

Within each episode's valid, rest-capable candidate set, independently
standardize the learned energy and the original physics energy. Rank by

`(1 - alpha) * physics_z + alpha * learned_z`.

Tune `alpha` over `{0, 0.1, 0.25, 0.5, 0.75, 1}` on validation seed 1042 using
the same normalized rotation+COM objective used for R1 checkpoint selection.
Freeze the selected alpha before evaluating seeds 17 and 2718. Candidates that
fail validity/rest remain masked, and low-consensus episodes still use physics
fallback.

## Selection

`alpha = 0.5` gives the best tuning objective (1.909 versus 1.952 for physics
alone and 1.937 for learned alone).

On the tuning bank:

- rotation: 55.02 deg to 54.52 deg;
- COM: 0.21457 to 0.20741;
- invalid: unchanged at 0%;
- rest event: unchanged at 99.04%.

## Three-seed macro average

| subset | physics rotation | blend rotation | physics COM | blend COM |
|---|---:|---:|---:|---:|
| all | 55.29 deg | 54.37 deg | 0.21239 | 0.20917 |
| box | 69.62 deg | 69.02 deg | 0.22617 | 0.22352 |

Validity remains 100% and rest-event rate is identical to physics selection.
Seed 17 still regresses overall rotation by 0.96 deg, but this is smaller than
the 1.67 deg regression from learned-only selection. Seed 2718 improves by
3.23 deg.

## Decision

Promote the 50/50 blend as the deployable experimental selector. It is a small,
variance-sensitive improvement, not a solution to multimodal future ambiguity.
The physics score remains necessary both as a hard constraint and as a
regularizing preference. A stronger future ranker needs richer observation
evidence or contrastive supervision across candidate draws.

The sealed test split remains unused.

## Artifact

- `runs/realistic_box_support_diffusion_v1/R2_ranker_blend.json`

