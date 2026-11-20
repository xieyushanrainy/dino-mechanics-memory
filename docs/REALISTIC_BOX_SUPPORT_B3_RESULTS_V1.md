# Realistic box support B3: final-generator boundary transfer

## Purpose

Repeat the counterfactual boundary probes with the final plateau generator
(B1e), rather than relying on the earlier B1d checkpoint.

## Sixteen-sample result on box episodes

| boundary | valid selected | consensus | rest event | tail speed | positive tail gap |
|---|---:|---:|---:|---:|---:|
| recorded box | 100% | 98.08% | 98.08% | 0.00967 | 0.000000009 |
| 0.75x box | 99.04% | 96.15% | 99.04% | 0.00459 | 0.000000011 |
| 1.25x box | 100% | 96.15% | 96.15% | 0.01291 | 0.0000140 |
| floor + nearest wall | 100% | 100% | 100% | 0.00324 | 0.00997 |

The expanded box and unseen floor-plus-wall representation transfer cleanly.
The 0.75x box has one failure among 104 box episodes: all 16 sampled rotations
are infeasible for the narrowed collider. The observed pose itself is feasible,
so this is sample coverage rather than an impossible input or chart
penetration.

## Thirty-two-sample narrow-box check

At 32 samples, all 104 box episodes have a valid selected trajectory, 100% rest
consensus, tail speed 0.00491, and effectively zero positive contact gap
(`1.29e-8` object radii). Thus the single 16-sample failure is resolved by
ordinary stochastic coverage; no projection is required.

## Decision

B1e supports recorded boxes, expanded boxes, an unseen floor-plus-wall plane
set, and narrowed boxes. Use at least 32 samples for substantial boundary
shrinkage; 16 is adequate for the recorded and expanded geometries. The claim
is limited to axis-aligned planes. Curved or oblique colliders remain future
work.

Counterfactual trajectories have no paired ground truth, so only intrinsic
physics metrics are reported. No oracle future information or sealed-test
example is used.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/B3_generalization.json`
- `runs/realistic_box_support_diffusion_v1/B3_shrink32_summary.json`
- `runs/realistic_box_support_diffusion_v1/B3_{shrink,expand,wall}_bank.pt`
- `runs/realistic_box_support_diffusion_v1/B3_shrink32_bank.pt`

