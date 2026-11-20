# E6: world-frame deformation diffusion

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Change

E6 rotates the canonical deformation targets into the fixed world frame before
diffusion.  At reconstruction, the predicted world displacement is added after
the rigid COM/rotation transform.  The aim was to make floor-normal compression
share one direction across rotating objects.

E6 resumes E5 and retains direct DINO, decoded pose/contact geometry, high-noise
training, rigid distillation, and the post-deformation penetration loss.

## Result

Step 500 was selected.  The complete reverse audit rejected the change:

| Metric | E5 canonical | E6 world |
|---|---:|---:|
| Soft first deformation RMSE / radius | **0.01904** | 0.01939 |
| Soft best-of-4 deformation RMSE / radius | **0.01853** | 0.01879 |
| Soft first direction cosine | **0.042** | 0.016 |
| Soft best-of-4 direction cosine | **0.057** | 0.036 |
| Soft amplitude / radius | 0.01113 | **0.01135** |
| Rigid false deformation / radius | **0.00108** | 0.00160 |
| Soft rebound / radius | **0.347** | 0.369 |
| Penetrating point-frames | 0.015% | **0.008%** |

World-frame targets reduce penetration slightly but degrade deformation
direction, spatial error, rigid preservation, rebound calibration, and path
rotation.  Object-relative canonical structure is useful; changing coordinates
does not resolve the missing deformation mode.

## Decision

Reject E6.  Retain E5 as the best balanced bank-free deformation architecture,
with the explicit limitation that sampled deformation direction remains weak.
E1b remains the stronger result for material-dependent path dynamics because it
learns soft rebound while preserving the rigid C1 path.

Test remained sealed.
