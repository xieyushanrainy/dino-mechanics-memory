# DINO soft-dynamics audit (E0)

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Result

E0 supports using DINO as a direct condition for a unified rigid/soft model,
but rejects using a pooled DINO descriptor as a standalone estimator of exact
soft-body dynamics.

The audit used the balanced, UID-disjoint floor cohorts in
`deformation_pure_cohorts_v1_candidate.json`: 61 soft and 61 rigid training
objects, then 13 soft and 13 rigid validation objects.  All eight retained
rollouts were summarized per UID.  The sealed test split was not opened.

| Validation diagnostic | Rigid | Soft |
|---|---:|---:|
| Median canonical deformation / radius | 0.00002% | 5.00% |
| Median post-contact rebound / radius | 2.16% | 32.72% |
| Mean late COM step / radius | 0.41% | 2.38% |

A DINO-only linear cohort probe classified 25/26 validation UIDs correctly
(96.15%).  This establishes that appearance contains a strong broad material
signal on this dataset.  Family labels were targets for this audit only and
will not be supplied to the trajectory model.

Within the 13 validation soft objects, ridge probes did not beat the training
mean for any continuous target:

| Soft-only target | DINO MAE | Mean-baseline MAE | Relative change |
|---|---:|---:|---:|
| Deformation amplitude / radius | 1.73% | 0.88% | -95.3% |
| Rebound / radius | 27.92% | 26.44% | -5.6% |
| Late COM step / radius | 1.49% | 1.08% | -38.2% |

## Decision

Proceed with direct DINO conditioning, but do not reintroduce a material gate,
stiffness regressor, or deformation-retrieval bank.  The diffusion model must
combine DINO with the observed point motion and GNN contact representation.
The next experiment freezes C1 and learns a zero-initialized residual path
denoiser on the balanced mixed cohort.  Acceptance requires visibly greater
soft rebound while retaining the rigid C1 path.

The full machine-readable result is
`runs/dino_soft_diffusion_v1/E0_dino_dynamics_audit.json` (run artifact, not
tracked).
