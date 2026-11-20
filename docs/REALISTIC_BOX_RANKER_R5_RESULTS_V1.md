# Realistic candidate ranker R5: rotation-weighted final selector

## Change

R4 showed that equal rotation/COM supervision primarily learned translational
compatibility. R5 uses the same full B1e candidate banks and architecture but
doubles normalized rotation error in the listwise target. Epoch 5 of 80 is
selected by the unchanged validation rotation+COM objective.

## Learned signal across three sampling seeds

Pure learned selection improves the three-seed macro average:

| subset | physics rotation | learned rotation | physics COM | learned COM |
|---|---:|---:|---:|---:|
| all | 56.04 deg | 54.13 deg | 0.21345 | 0.21268 |
| box | 71.12 deg | 68.51 deg | 0.22828 | 0.22744 |

Validity and rest-event rates are unchanged. A 50/50 standardized
physics/learned blend is more balanced: it improves the three-seed overall
means by 0.99 deg rotation and 0.00275 COM, and box means by 1.51 deg rotation
and 0.00169 COM.

## Full evaluator and trust region

On seed 1042, the unconstrained blend improves overall rotation 54.67 to
53.71 deg and COM 0.21489 to 0.21242, but spike rises from 13.94% to 16.35%.
It is not promoted.

With the fixed 0.05-standard-deviation physics trust region:

| metric | B1e physics | R5 trusted blend |
|---|---:|---:|
| overall rotation | 54.67 deg | 54.57 deg |
| overall COM | 0.21489 | 0.21090 |
| overall invalid | 0% | 0% |
| overall floating | 0.186% | 0.205% |
| overall rest speed | 0.00936 | 0.00932 |
| overall spike | 13.94% | 13.94% |
| box rotation | 68.45 deg | 68.43 deg |
| box COM | 0.22942 | 0.22708 |
| box spike | 8.65% | 8.65% |

Across three banks, the trusted blend improves overall rotation by 0.21 deg
and COM by 0.00198. Box rotation improves by 0.07 deg; box COM is effectively
flat (+0.00028). Only 19--26 of 208 choices change per seed.

## Decision

The deployable generator is B1e. Physics-only consensus remains the strictest
default. The recommended learned-selector mode is R5 with `alpha=0.5` and
physics margin `0.05`; it is conservative, preserves hard validity/rest gates,
and shows a small overall gain without spike regression on the integrated
validation rollout. The unbounded learned or blended selectors are not
recommended.

No oracle future information, output projection, or sealed-test example is
used at inference/evaluation.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/R5_rotation_ranker.pt`
- `runs/realistic_box_support_diffusion_v1/R5_rotation_ranker_robustness.json`
- `runs/realistic_box_support_diffusion_v1/R5_rotation_ranker_blend.json`
- `runs/realistic_box_support_diffusion_v1/R5_integrated_trust_eval.json`

