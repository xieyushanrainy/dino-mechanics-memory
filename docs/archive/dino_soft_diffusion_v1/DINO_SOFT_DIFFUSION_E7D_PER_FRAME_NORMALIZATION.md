# E7d: per-frame latent normalization

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Change

E7d standardizes each of the 59 latent frames independently instead of using
one global per-channel mean and scale. This tests whether mixing pre-impact,
impact, rebound, and rest distributions makes some temporal tokens difficult
to learn. The architecture, losses, DINO condition, and clean-latent objective
otherwise match E7b.

## Result

The selected checkpoint was step 3,000. Four-sample full reverse validation:

| Metric | E7b global normalization | E7d per-frame normalization |
|---|---:|---:|
| Soft first deformation RMSE / radius | **0.01720** | 0.01722 |
| Soft best-of-4 deformation RMSE / radius | 0.01641 | **0.01630** |
| Soft first direction cosine | 0.0435 | 0.0434 |
| Soft best-of-4 direction cosine | **0.1132** | 0.1128 |
| Soft amplitude / radius | **0.00746** | 0.00733 |
| Rigid false deformation / radius | **0.00077** | 0.00078 |
| Soft rebound / radius | 0.345 | 0.346 (target 0.340) |
| Penetrating point-frames | 0.0031% | **0.0027%** |

## Decision

Reject per-frame normalization as a meaningful improvement. Its small gains in
best-of-4 RMSE and penetration are offset by unchanged direction, lower
amplitude, and slightly worse first-sample error and rigid leakage. E7b remains
the compact-latent reference; E5 remains the balanced point-deformation model.

Checkpoint:
`runs/dino_soft_diffusion_v1/E7d_per_frame_latent_diffusion_best.pt`

Test remained sealed.
