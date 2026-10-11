# Net-wrench boundary-aware diffusion results v1

**Date:** 2026-10-11  
**Status:** active iterative probe; N1 rejected  
**Dataset:** realistic rigid v3, 4,137 train / 208 validation  
**Sealed test:** not used

## N0 — compact representation audit

The 18-channel net-wrench recurrence is expressive: validation reconstruction
error is 2.47e-7 radii for COM and 0.082 degrees for rotation. It removes the
per-plane allocation ambiguity and closest-point discontinuity of the preceding
54-channel experiment.

## N1 — oracle-contact epsilon diffusion

N1 used dynamic boundary cross-attention, late-weighted trajectory supervision,
zero-gap attraction for active planes, inactive penetration repulsion, inward
velocity loss, and rest force/torque losses. Inference was ordinary DDIM without
projection or guidance.

| Step | Best rotation | COM RMSE | Invalid | Floating | Spike | Joint success |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 98.64 deg | 3.26 radii | 99.64% | 51.40% | 100.0% | 0% |
| 1,000 | 102.26 deg | 3.44 radii | 99.76% | 46.42% | 99.52% | 0% |

The denoising loss fell from 2.65 to 1.37 and floating improved, but nearly every
trajectory penetrated a boundary. The model learned coarse translation while
small net-wrench errors accumulated into invalid paths. N1 was stopped after two
checkpoints without joint improvement.

**Decision:** reject N1 and run the preregistered N2 clean-wrench (`x0`)
prediction branch. Predicted contact remains gated off.

## Artifacts

- `runs/net_wrench_diffusion_v1/N0_audit.json`
- `runs/net_wrench_diffusion_v1/N1_epsilon_oracle_2500.json`
- `runs/net_wrench_diffusion_v1/N1_epsilon_oracle_2500_step1000.pt`
