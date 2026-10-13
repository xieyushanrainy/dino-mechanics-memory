# B1 fixed-boundary joint fine-tuning results

## Material Passport

- Origin Skill: academic-research-suite experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-10-13
- Verification Status: VERIFIED ON VALIDATION
- Sealed Test Used: no

## Experiment

B1 added a permutation-invariant plane-set encoder to the selected realistic
floor support denoiser and jointly fine-tuned all weights on the paired
4,137-episode floor/box cache. The native boundary chart generated COM inside
rotation-dependent free, one-sided or bounded coordinates. Inference used the
same deployable two-pass support proposal, 16 samples, four-vote consensus and
physics ranking as the floor model; no oracle contact, support face or onset was
used.

The fixed validation objective selected step 2,500. Training continued through
step 4,000 and had flattened, confirming rather than guessing the checkpoint.

## Deployable validation

| Panel / metric | zero-connected floor initialization | B1 step 2,500 | change |
|---|---:|---:|---:|
| box best-of-16 rotation | 50.14 deg | **35.77 deg** | -14.37 deg |
| box selected rotation | 77.13 deg | **65.01 deg** | -12.12 deg |
| box selected COM RMSE | 0.352 m | **0.196 m** | -44.3% |
| box selected penetration | 0.00% | **0.00%** | unchanged |
| box selected floating | 0.00% | **0.00%** | unchanged |
| box selected rest speed | 0.01265 | **0.01210** | improved |
| box selected spike rate | 15.38% | **9.62%** | improved |
| corner/edge best-of-16 rotation | 54.67 deg | **41.30 deg** | -13.36 deg |
| corner/edge selected COM RMSE | 0.361 m | **0.231 m** | -36.1% |
| floor best-of-16 rotation | **24.07 deg** | 23.53 deg | -0.54 deg |
| floor selected rotation | **40.89 deg** | 46.37 deg | +5.48 deg |
| floor selected floating | **0.37%** | 4.12% | +3.75 points |

All 208 B1 validation episodes reached consensus. The result demonstrates that
the native box representation is learnable and handles multi-plane contacts,
but unrestricted joint fine-tuning fails the floor-preservation requirement.

## Decision

B1 is a capability pass and architecture-selection failure. Proceed to B1b:
freeze the complete selected floor generator and train a zero-initialized
boundary residual that is active only when the supplied collider set contains
more than the floor. This makes floor preservation structural rather than a
soft loss trade-off.

Artifacts:

- `runs/realistic_box_support_diffusion_v1/B1_fixed_best.pt`
- `runs/realistic_box_support_diffusion_v1/B1_fixed.json`
- `runs/realistic_box_support_diffusion_v1/B1_fixed_eval.json`
- `runs/realistic_box_support_diffusion_v1/B1_floor_initialization_eval.json`
