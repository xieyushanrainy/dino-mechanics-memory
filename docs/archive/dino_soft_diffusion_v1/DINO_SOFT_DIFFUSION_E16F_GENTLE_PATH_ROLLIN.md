# E16f: gentle path-emphasized roll-in

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-22
- Verification Status: VERIFIED on the 208-episode UID-disjoint validation split
- Version Label: E16f

## Question

Can a shorter 25-step continuation with 1.5-times path loss retain E16d's
contact-patch quality while closing its marginal path gap?

## Result

| Metric | E16d | E16e | E16f | Gate |
|---|---:|---:|---:|---:|
| Patch-area ratio | 2.9806 | 3.3591 | **3.0457** | <= 3.25 |
| Pressure-centre error / radius | 0.5282 | **0.4730** | 0.4944 | <= 0.63 |
| COM RMSE / radius | 0.5933 | **0.5512** | 0.5715 | <= 0.59 |
| Rotation error | 60.37 deg | **52.52 deg** | 56.75 deg | <= 60 deg |
| Contact F1 | **0.9327** | 0.9192 | 0.9234 | >= 0.91 |
| Soft deformation direction | 0.0827 | **0.0869** | 0.0855 | >= 0.055 |
| Rigid leakage / radius | **0.000286** | 0.000372 | 0.000342 | <= 0.0015 |

E16f passes every gate.  It establishes the final training schedule: ordinary
joint diffusion, generated-state roll-in, then a short lower-rate path-emphasis
phase.  E16g reruns that complete schedule from random initialization in one
command so the selected artifact has no continuation-checkpoint provenance.

Artifacts:

- `runs/dino_soft_diffusion_v1/E16f_gentle_path_rollin.pt`;
- `runs/dino_soft_diffusion_v1/E16f_gentle_path_rollin.json`.
