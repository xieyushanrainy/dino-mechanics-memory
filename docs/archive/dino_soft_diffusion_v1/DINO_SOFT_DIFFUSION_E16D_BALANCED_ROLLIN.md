# E16d: balanced consolidated model with generated-state roll-in

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run, validate, and iterate
- Origin Date: 2026-10-22
- Verification Status: VERIFIED on the 208-episode UID-disjoint validation split
- Version Label: E16d

## Changes from E16c

E16d retains the same consolidated architecture and still trains from random
initialization in one command.  It changes only training behavior:

1. freeze the embedded deformation codec after its 3,000-step warm-up;
2. add explicit contact-active binary supervision;
3. strengthen patch-area and rigid-leakage weights; and
4. finish with 100 generated-state roll-in updates: 27 reverse steps without
   gradients followed by three differentiable steps.

## Result

| Metric | E15d | E16c | E16d | E16 gate |
|---|---:|---:|---:|---:|
| Patch-area ratio | 2.9457 | 3.6359 | **2.9806** | <= 3.25 |
| Pressure-centre error / radius | 0.5686 | 0.5714 | **0.5282** | <= 0.63 |
| COM RMSE / radius | **0.5355** | 0.5785 | 0.5933 | <= 0.59 |
| Rotation error | **54.67 deg** | 57.02 deg | 60.37 deg | <= 60 deg |
| Contact F1 | 0.9299 | 0.8647 | **0.9327** | >= 0.91 |
| Soft deformation direction | 0.0619 | **0.0830** | 0.0827 | >= 0.055 |
| Rigid leakage / radius | 0.001351 | 0.007782 | **0.000286** | <= 0.0015 |

Generated-state roll-in fixes all three E16c failures.  E16d passes patch,
pressure, contact, soft-deformation, and rigid-leakage gates.  Its final path is
narrowly outside the deliberately strict parity envelope by 0.0033 radii COM
and 0.37 degrees rotation.

The internally selected step-2025 snapshot is not preferable: it has 0.6190
COM RMSE and 3.3068 patch-area ratio despite 56.29-degree rotation and 0.9343
contact F1.  Step 2,100 is therefore the balanced E16d checkpoint.

## Decision

The architectural consolidation succeeds: the final artifact contains all
post-trunk learned functions and has no intermediate model dependency.  Use the
remaining budget for a short path-emphasized continuation of generated-state
roll-in to test whether the two marginal path misses close without giving back
the five passed physics/deformation gates.

Artifacts:

- `runs/dino_soft_diffusion_v1/E16d_balanced_rollin_final.pt`;
- `runs/dino_soft_diffusion_v1/E16d_balanced_rollin.json`;
- `runs/dino_soft_diffusion_v1/E16d_balanced_rollin_best_audit.json`.
