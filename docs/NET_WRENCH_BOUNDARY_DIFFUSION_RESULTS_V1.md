# Net-wrench boundary-aware diffusion results v1

**Date:** 2026-10-11  
**Status:** active iterative probe; N1--N5 and K1 rejected  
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

## N2 — oracle-contact clean-wrench diffusion

Changing only the prediction target from epsilon to clean normalized wrench
substantially improved learnability:

| Step | Best rotation | COM RMSE | Invalid | Floating | Rest speed | Rest angular | Joint success |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 93.67 deg | 0.376 radii | 99.52% | 39.08% | 0.028 | 24.17 deg/frame | 0% |
| 1,000 | 87.20 deg | 0.319 radii | 100.0% | 37.83% | 0.024 | 20.68 deg/frame | 0% |

Contact F1 reached 0.873, so the model learned oracle-correlated contact timing and
coarse dynamics. It nevertheless failed boundary validity. A fixed committed-
sample audit found sustained, deep penetration: 60.86% of valid frames were below
-0.01 radii, median minimum gap was -0.086 radii, and the 5th percentile was
-0.779 radii. This is not a threshold artefact.

**Decision:** reject N2 and test N3 by resuming its checkpoint with an asymmetric,
boundary-dominant signed-distance and contact-normal-velocity objective. N3 must
improve penetration and floating jointly; predicted contact remains gated off.

## N3 — asymmetric boundary-dominant continuation

N3 resumed N2 with a 0.01-radius margin, 5x active-side penetration cost,
contact-normal-velocity loss, 10x overall physics weight, and a lower learning
rate. It found the expected but unacceptable opposite extreme:

| Continuation step | Best rotation | Invalid | Floating | Spike | Rest speed | Joint success |
|---:|---:|---:|---:|---:|---:|---:|
| 250 | 103.87 deg | 96.39% | 79.33% | 32.69% | 0.034 | 0% |
| 500 | 91.17 deg | **65.87%** | 91.74% | 24.52% | 0.021 | 0% |

N3 crossed the invalidity gate by moving objects away from oracle-active planes;
it did not learn seated contact. This demonstrates the floating/penetration
tradeoff directly and rejects scalar penalty escalation as the solution.

**Decision:** reject N3. N4 will address diffusion-timestep exposure: x0 physics
losses will be applied at all noisy timesteps rather than only the cleaner half,
using a symmetric zero-gap target and moderate weights.

## N4 — all-timestep boundary supervision

N4 resumed N2 with physics losses on all diffusion timesteps, zero target
clearance, moderate 2x active penetration asymmetry and 5x physics weight.

| Continuation step | Best rotation | COM RMSE | Invalid | Floating | Spike | Rest speed | Joint success |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 94.75 deg | 0.330 | 93.63% | 71.41% | 44.23% | 0.018 | 0% |
| 500 | **83.78 deg** | **0.298** | 96.63% | 49.39% | 20.19% | 0.019 | 0% |

All-timestep x0 supervision improved rotation, COM, spikes and rest, but did not
produce boundary-valid paths. Global body wrench remains insufficiently tied to
the active plane even when oracle identity enters cross-attention.

**Decision:** reject N4. The next structural test is a learned plane allocator.
It must first reconstruct plausible trajectories from oracle net wrench; only a
passing allocator may be inserted into diffusion.

## N5 — learned plane allocator oracle-wrench gate

The allocator received ground-truth net force/torque, oracle-active planes and
current recurrent geometry. It parameterized nonnegative normal plus tangential
plane impulse; angular change used `r(q) x J` plus a penalized learned contact
correction. Only allocated wrench drove contacted frames.

| Step | COM RMSE | Rotation | Invalid | Floating | Rest angular |
|---:|---:|---:|---:|---:|---:|
| 500 | 1.56 radii | 87.99 deg | 97.12% | 29.79% | 164.74 deg/frame |
| 1,000 | 1.18 radii | 86.79 deg | 99.52% | **14.97%** | 247.71 deg/frame |

N5 learned to place objects near active planes, but could not reconstruct the
known body wrench or stable rotation. It fails the pre-diffusion decoder gate;
putting it inside diffusion would confound allocator and generator errors.

**Decision:** reject N5 without diffusion training. Use single-object Kubric as
a control for whether the observed failure is realistic-data-specific.

## K0/K1 — single-object Kubric control

A Kubric-specific cache adapter added exact floor geometry, 512 persistent
surface samples, and contact/rest labels to 4,289 train and 1,193 validation
trajectories. K0 compact recurrence reconstruction passed at 4.35e-7 radii COM
and 0.082 degrees rotation.

K1 trained x0 net-wrench diffusion with the Kubric temporal backbone and
all-timestep boundary supervision:

| Step | Best rotation | COM RMSE | Invalid | Floating | Spike | Joint success |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 73.55 deg | 1.53 | 78.58% | 74.16% | 1.42% | 0% |
| 1,000 | **66.68 deg** | 1.19 | 80.22% | 79.13% | 0.67% | 0% |
| 1,500 | 68.57 deg | **0.933** | 93.42% | **45.40%** | 0.34% | 0% |

The shorter, single-plane domain makes smoothness and angular rest learnable,
but still does not balance penetration and floating. Contact F1 was 0.9996, so
discrete timing was not the blocker.

**Decision:** reject K1. K2 will generate nonnegative floor clearance as a
native diffusion coordinate together with rotation and tangential motion. This
is a decoder parameterization, not inference-time pose correction.

## Artifacts

- `runs/net_wrench_diffusion_v1/N0_audit.json`
- `runs/net_wrench_diffusion_v1/N1_epsilon_oracle_2500.json`
- `runs/net_wrench_diffusion_v1/N1_epsilon_oracle_2500_step1000.pt`
- `runs/net_wrench_diffusion_v1/N2_x0_oracle_2500_step1000.pt`
- `runs/net_wrench_diffusion_v1/N2_x0_oracle_gap_diagnostic.json`
- `runs/net_wrench_diffusion_v1/N3_x0_boundary_1000_step500.pt`
- `runs/net_wrench_diffusion_v1/N4_x0_all_steps_750_step500.pt`
- `runs/net_wrench_diffusion_v1/N5_allocator_3000_step1000.pt`
- `runs/net_wrench_diffusion_v1/kubric_physics_cache.pt`
- `runs/net_wrench_diffusion_v1/K0_kubric_audit.json`
- `runs/net_wrench_diffusion_v1/K1_kubric_x0_2500_step1500.pt`
