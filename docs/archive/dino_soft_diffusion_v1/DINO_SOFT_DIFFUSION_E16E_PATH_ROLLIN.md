# E16e: strong path-emphasized roll-in continuation

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-22
- Verification Status: VERIFIED on the 208-episode UID-disjoint validation split
- Version Label: E16e

## Question

Can 50 additional generated-state roll-in updates with twice-weighted path loss
close E16d's marginal COM/rotation gap without degrading its physics gains?

## Result

| Metric | E16d | E16e | Gate |
|---|---:|---:|---:|
| Patch-area ratio | **2.9806** | 3.3591 | <= 3.25 |
| Pressure-centre error / radius | 0.5282 | **0.4730** | <= 0.63 |
| COM RMSE / radius | 0.5933 | **0.5512** | <= 0.59 |
| Rotation error | 60.37 deg | **52.52 deg** | <= 60 deg |
| Contact F1 | **0.9327** | 0.9192 | >= 0.91 |
| Soft deformation direction | 0.0827 | **0.0869** | >= 0.055 |
| Rigid leakage / radius | **0.000286** | 0.000372 | <= 0.0015 |

The path and pressure gains are large and all other metrics remain valid, but
patch area crosses the acceptance boundary.  E16e is therefore rejected as the
balanced final checkpoint.  It motivates E16f: half as many continuation steps
with a gentler 1.5 path weight.

Artifacts:

- `runs/dino_soft_diffusion_v1/E16e_path_rollin.pt`;
- `runs/dino_soft_diffusion_v1/E16e_path_rollin.json`.
