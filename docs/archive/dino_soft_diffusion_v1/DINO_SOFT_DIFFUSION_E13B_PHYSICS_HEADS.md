# E13b: physics-head-only adaptation

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

**Date:** 2026-10-18  
**Split:** training and validation only  
**Inference oracle / projection:** none / none

## Motivation

E13a improved apex decay, terminal relaxation, and deformed support, but its
shared fine-tune reduced first-sample deformation direction by 12.6%. E13b
tests whether that regression is shared-representation drift rather than an
unavoidable physics/shape conflict.

## Change from E13a

E13b resumes the original E11b checkpoint. The shared input projection,
temporal residual blocks, DINO encoder, and deformation-latent head are frozen.
Only the path-residual and contact-state output heads are trained with the same
decoded apex, relaxation, and deformed-support losses. This is still a model
change: inference samples the learned output directly and applies no pose
correction.

Training ran for 1,500 MPS steps at 5e-5; validation selected step 1,250.

## Matched full-reverse result

| Metric | E11b | E13a | E13b |
|---|---:|---:|---:|
| successive-apex loss | 0.008493 | **0.005095** | 0.005167 |
| terminal relaxation loss | **0.000518** | 0.000483 | 0.000559 |
| deformed-support loss | 0.08116 | **0.07546** | 0.07614 |
| soft first direction | **0.0536** | 0.0469 | 0.0503 |
| soft best-of-4 direction | **0.1181** | 0.1170 | 0.1137 |
| rigid false deformation | 0.000748 | **0.000639** | 0.000739 |

## Decision

Freezing the deformation representation recovers about half of E13a's lost
first-sample direction while retaining almost all of its apex and support
improvement. It does not improve terminal relaxation and therefore does not
replace E13a as the better resting model. E13b is retained as the conservative
generator ablation. The next selector experiment should use hard,
candidate-intrinsic checks—nonpenetration, robust apex decay, and deformed
support for candidates that claim to be settled—then apply the learned ranker
only among admissible candidates.

## Artifacts

- `runs/dino_soft_diffusion_v1/E13b_physics_heads_best.pt`
- `runs/dino_soft_diffusion_v1/E13b_physics_heads.json`
