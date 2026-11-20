# Realistic box support B1d: low-rate continuation

## Change

Continue B1c for 6,000 additional updates at half the learning rate (`5e-6`).
The checkpoint is selected only by the fixed validation denoising objective.

## Training result

- additional runtime: 29.1 minutes on Apple MPS
- selected continuation step: 5,500 (11,500 total updates)
- box validation denoising MSE: 0.2654 to 0.2534
- final check regressed to 0.2561, so step 5,500 is retained
- floor validation MSE remains exactly 0.1892
- sealed test split not used

## Deployable 16-sample validation

| subset | best rotation | selected rotation | selected COM | invalid | floating | rest speed | spike | consensus |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| floor (104) | 24.07 deg | 40.89 deg | 0.2004 | 0.0% | 0.37% | 0.00486 | 19.23% | 100.0% |
| box (104) | 37.92 deg | 69.35 deg | 0.2284 | 0.0% | 0.0% | 0.01272 | 12.50% | 98.08% |
| box single-plane contact (61) | 33.75 deg | 65.80 deg | 0.2097 | 0.0% | 0.0% | 0.01311 | 13.11% | 96.72% |
| box edge/corner contact (43) | 43.84 deg | 74.38 deg | 0.2550 | 0.0% | 0.0% | 0.01216 | 11.63% | 100.0% |

Relative to B1c, box best-of-16 rotation improves 1.44 deg and selected
rotation improves 3.90 deg. COM is essentially unchanged; spike rate rises by
1.92 percentage points. The checkpoint is promoted for the boundary and ranker
experiments because it has the stronger trajectory distribution and preserves
floor behavior exactly. Selection remains the larger error source.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/B1d_plateau.json`
- `runs/realistic_box_support_diffusion_v1/B1d_plateau_best.pt`
- `runs/realistic_box_support_diffusion_v1/B1d_plateau_eval.json`

