# Realistic box support B1b: protected floor residual

## Question

Can box behaviour be learned without the floor regression observed in B1?

## Change

The deployable floor denoiser is frozen and evaluated unchanged for one-plane
scenes.  A zero-initialized temporal residual, conditioned on a permutation-
invariant set of boundary planes, is enabled only when more than one plane is
present.  Training uses all 2,069 box episodes; the 2,068 floor episodes are
not replayed because their forward path has no trainable contribution.

No ground-truth future contact labels are used at inference, no trajectory is
projected after sampling, and the sealed test split is not used.

## Training

- device: Apple MPS
- batch size: 64
- optimizer: AdamW, learning rate `1e-5`
- steps: 4,000 (18.7 minutes)
- selected checkpoint: step 4,000
- validation box denoising MSE: 0.4222 at step 500 to 0.3077 at step 4,000
- validation floor denoising MSE: exactly fixed at 0.1892

The curve had not plateaued at 4,000 steps.

## Deployable validation rollouts (16 samples)

| subset | episodes | best-of-16 rotation | selected rotation | selected COM RMSE | invalid | floating | rest speed | spike |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| floor | 104 | 24.07 deg | 40.89 deg | 0.2004 | 0.0% | 0.37% | 0.00486 | 19.23% |
| box | 104 | 42.94 deg | 79.82 deg | 0.2928 | 0.0% | 0.0% | 0.01301 | 18.27% |
| box, one active plane | 61 | 39.55 deg | 72.62 deg | 0.2738 | 0.0% | 0.0% | 0.01420 | 13.11% |
| box, edge/corner | 43 | 47.76 deg | 90.03 deg | 0.3198 | 0.0% | 0.0% | 0.01131 | 25.58% |

Consensus approved 207/208 episodes. The remaining episode used plurality
fallback. The boundary-native chart made all selected trajectories
non-penetrating.

## Interpretation

The structural protection works: floor rollout metrics reproduce the original
floor model exactly, eliminating B1's floor regression. The residual also
learns the box denoising objective steadily. However, its box rollouts are not
yet as accurate as the unrestricted B1 model (B1: 35.77 deg best-of-16 and
65.01 deg selected rotation). The most likely cause is under-training and the
smaller residual capacity: the loss was still improving at the final step.

This is a useful architecture-selection result rather than the final model.
Continue training the box residual, but retain this protected composition so
floor capability cannot be forgotten.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/B1b_protected.json`
- `runs/realistic_box_support_diffusion_v1/B1b_protected_best.pt`
- `runs/realistic_box_support_diffusion_v1/B1b_protected_eval.json`

