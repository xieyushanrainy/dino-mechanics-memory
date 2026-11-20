# E13a: dissipative path and deformed-support generation

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

**Date:** 2026-10-18  
**Split:** training and validation only; test remains sealed  
**Inference oracle:** none  
**Pose/deformation projection:** none

## Question

Can E11b learn lower successive bounce apices and a credible deformed resting
support directly in its generated distribution, before applying any selector?

## Method

E13a resumes the selected E11b joint path/contact/deformation checkpoint and
backpropagates three losses through the decoded clean sample:

1. **Successive-apex decay.** Recorded contact timing defines training-only
   flight windows. Non-contact holes of at most two frames are closed and only
   flights of at least four frames are counted. The next predicted COM apex
   may not exceed the previous apex by more than 0.02 object radii.
2. **Terminal relaxation.** Episodes that are settled in the recording train
   the final six predicted frames toward low COM, angular, and deformation
   velocity.
3. **Deformed support.** The generated deformation is transformed with the
   generated pose. A soft contact patch penalizes penetration and a terminal
   COM projection lying outside the patch's support extent.

DINO remains a material-response input. It does not predict a separate
"should settle" probability. The losses alter generation only; inference is
ordinary 30-step diffusion.

## Configuration

- start: `E11b_coupled_generation_best.pt`
- 1,500 MPS steps, batch 12, learning rate 2e-5
- apex / terminal / support weights: 20 / 10 / 0.2
- selected checkpoint: step 1,500
- matched full-reverse audit: four candidates per validation episode, fixed
  seeds for both E11b and E13a

## Result

| Validation metric | E11b | E13a | Change |
|---|---:|---:|---:|
| successive-apex loss | 0.008493 | **0.005095** | **-40.0%** |
| terminal relaxation loss | 0.000518 | **0.000483** | **-6.8%** |
| deformed-support loss | 0.08116 | **0.07546** | **-7.0%** |
| soft rebound | 0.1804 | **0.1210** | **-32.9%** |
| rigid rebound | 0.1491 | **0.1344** | **-9.9%** |
| soft first direction | **0.0536** | 0.0469 | -12.6% |
| soft best-of-4 direction | **0.1181** | 0.1170 | -1.0% |
| rigid false deformation | 0.000748 | **0.000639** | -14.6% |

## Decision

The decoded physics losses do survive full reverse diffusion, so E13a validates
the model-side route. It is not yet the selected deployment model because the
shared fine-tune shifts first-sample deformation direction. E13b should resume
E11b and adapt only its path and contact output heads, leaving the shared
deformation representation fixed. A selector experiment is justified only
after this generator-side trade-off has been tested.

## Artifacts

- `runs/dino_soft_diffusion_v1/E13a_dissipative_generation_best.pt`
- `runs/dino_soft_diffusion_v1/E13a_dissipative_generation.json`
- `runs/dino_soft_diffusion_v1/E13_baseline_matched_audit.json`
- `runs/dino_soft_diffusion_v1/E13a_matched_audit.json`
