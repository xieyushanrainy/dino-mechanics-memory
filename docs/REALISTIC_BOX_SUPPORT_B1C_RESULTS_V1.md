# Realistic box support B1c: full-capacity protected residual

## Change

B1b protected the floor generator but used a 96-channel, 3-block box residual.
B1c raises the box residual to the floor generator's 192 channels and 6 blocks.
The floor generator remains frozen and the residual remains exactly gated off
for one-plane floor scenes.

## Training

- all 2,069 training box episodes
- Apple MPS, 6,000 steps, batch 64, AdamW at `1e-5`
- 33.0 minutes
- selected checkpoint: step 6,000
- box validation denoising MSE: 0.3711 at step 500 to 0.2654 at step 6,000
- floor validation denoising MSE: fixed at 0.1892
- curve had not plateaued at the stopping budget

## Deployable validation rollouts

All results use 16 samples, inferred contact/rest plans, physics consensus, no
future labels, and no post-sampling projection. The sealed test split was not
used.

| subset | episodes | best-of-16 rotation | selected rotation | selected COM RMSE | invalid | floating | rest speed | spike |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| floor | 104 | 24.07 deg | 40.89 deg | 0.2004 | 0.0% | 0.37% | 0.00486 | 19.23% |
| box | 104 | 39.36 deg | 73.25 deg | 0.2292 | 0.0% | 0.0% | 0.01302 | 10.58% |
| box, one active plane | 61 | 34.20 deg | 70.30 deg | 0.2069 | 0.0% | 0.0% | 0.01345 | 13.11% |
| box, edge/corner | 43 | 46.67 deg | 77.42 deg | 0.2609 | 0.0% | 0.0% | 0.01240 | 6.98% |

Consensus approved 207/208 episodes. One used plurality fallback.

## Decision

Full capacity materially improves B1b: box best rotation improves by 3.59 deg,
selected COM by 0.064, and spike rate by 7.69 percentage points. It also
preserves floor behavior exactly. It still trails unrestricted B1 on box
accuracy (35.77 deg best rotation, 65.01 deg selected rotation, 0.196 COM), but
B1 regressed floor behavior. B1c is therefore the safer architecture and is
continued to convergence in the next experiment.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/B1c_full_capacity.json`
- `runs/realistic_box_support_diffusion_v1/B1c_full_capacity_best.pt`
- `runs/realistic_box_support_diffusion_v1/B1c_full_capacity_eval.json`

