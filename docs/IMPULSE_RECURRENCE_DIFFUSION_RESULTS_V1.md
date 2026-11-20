# Impulse-recurrence diffusion results v1

**Date:** 2026-10-11  
**Status:** analyzed; oracle-contact gate failed  
**Dataset:** realistic rigid v3, 4,137 train / 208 validation  
**Sealed test:** not used

## Result

The learned-only causal decoder is feasible and can reconstruct the dataset from
oracle wrenches, but diffusion over per-frame/per-plane wrenches did not produce
plausible raw rollouts. Oracle contact identity and timing did not rescue it, so
predicted-contact training was not run.

This is a negative result for the tested output factorization, not for diffusion
over multimodal trajectories in general. Direct SE(3) diffusion remains much
better on rotation (35.94 degrees versus about 100 degrees here), although its
boundary validity is also poor.

## What was implemented

The denoiser samples initial linear/angular velocity, six contact activations,
six per-plane impulses, and residual external wrench. COM and rotation are not
separate outputs. They exist only after the differentiable recurrence integrates
the sampled causes.

Every denoising step reconstructs a provisional clean trajectory, transforms the
canonical surface, recomputes plane gaps and velocities, and feeds those plane
tokens back through cross-attention. In the final ablation, sampled contact force
also generates angular change through the closest rotation-dependent lever arm:

```text
delta_v = gravity + residual_force + sum(J_m)
delta_omega = residual_torque + sum(r_m(q) x J_m + learned_correction_m)
```

All reported metrics are on raw DDIM samples. There is no projection, seated
descent, test-time guidance, filtering, or oracle sample selection.

## Representation audits

| Decoder | Validation COM error | Validation rotation error | Decision |
|---|---:|---:|---|
| independent angular impulse | 2.47e-7 radii mean | 0.082 deg mean | pass |
| lever-arm-coupled torque | 2.47e-7 radii mean | 0.36 deg mean, 0.082 deg p95 | pass with rare closest-point-switch outliers |

The audits show that the recurrence can express the recorded trajectories. The
learned residual wrench is necessary: frame-sampled free-flight trajectories
contain median residual linear and angular changes of about 0.016 and 0.019 per
frame respectively.

## Validation experiments

Four deterministic DDIM samples were evaluated per episode at each checkpoint.

| Run | Checkpoint | Best rotation | COM RMSE | Invalid | Active floating | Rest speed | Rest angular | Joint success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 independent impulses | 2,500 | 102.74 deg | 5.47 radii | 95.07% | 75.69% | 0.602 | 56.95 deg/frame | 0% |
| R1b + recurrent path loss | 500 continuation | 103.17 deg | **2.67 radii** | 96.51% | **67.93%** | **0.330** | 59.33 deg/frame | 0% |
| R1b + recurrent path loss | 1,500 continuation | 101.86 deg | 4.23 radii | 94.23% | 77.03% | 0.516 | 114.70 deg/frame | 0% |
| R1c lever-arm coupled | 500 | **100.07 deg** | 8.83 radii | **84.86%** | 88.19% | 0.943 | 71.35 deg/frame | 0% |
| R1c lever-arm coupled | 2,000 | 101.22 deg | 7.46 radii | 86.54% | 87.65% | 0.797 | 60.48 deg/frame | 0% |

The registered R1 pass gates were rotation <=38 degrees, invalidity <70%,
floating <15%, spike rate <5%, and joint success >=30%. No checkpoint approached
the joint gate; spike rates remained above 94%. R1b and R1c were stopped after
two non-improving scored checkpoints. R2 predicted contact was therefore gated
off.

## Why it failed

1. **Integration is ill-conditioned.** Small correlated errors in early force or
   angular change accumulate through 59 frames. Channel-wise diffusion loss fell
   steadily while raw rollout metrics oscillated.
2. **The wrench target is non-identifiable.** Several allocations across active
   planes and learned residuals can yield similar one-step motion. Diffusion is
   asked to model this redundant space even though evaluation cares about the
   integrated state.
3. **Lever-arm coupling creates a real optimization tradeoff.** A contact-force
   error simultaneously changes translation and torque. Coupling improved the
   best early rotation/invalidity slightly, but worsened COM and floating.
4. **Closest-point contact is discontinuous.** Near edges, corners, and symmetric
   poses, tiny pose changes can switch the chosen surface point and torque arm.
   This caused rare reconstruction outliers and adds denoising instability.
5. **Oracle timing is insufficient.** R1 already supplies exact active planes and
   frames. Its failure isolates continuous wrench generation rather than the
   discrete contact classifier.

## Defensible next experiment

Diffuse a six-dimensional net body wrench per frame, integrate it causally, and
use a second learned contact allocator to explain that wrench with plane-local
nonnegative impulses and lever arms. This removes most per-plane target
non-identifiability while preserving impulse as the cause of motion. It should
first pass the same oracle reconstruction and raw-rollout gates; predicted
contact should remain gated off until then.

## Artifacts

- `runs/impulse_recurrence_diffusion_v1/R0_audit.json`
- `runs/impulse_recurrence_diffusion_v1/R0b_coupled_audit.json`
- `runs/impulse_recurrence_diffusion_v1/R1_oracle_2500.json`
- `runs/impulse_recurrence_diffusion_v1/R1b_oracle_trajectory_2500_step1500.pt`
- `runs/impulse_recurrence_diffusion_v1/R1c_oracle_coupled_2500_step2000.pt`

The interrupted R1b/R1c runs intentionally have checkpoint files rather than a
final JSON report; each checkpoint contains the complete metric curve to that
point.
