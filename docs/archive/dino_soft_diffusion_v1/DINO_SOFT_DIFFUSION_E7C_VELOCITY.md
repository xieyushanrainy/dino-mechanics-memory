# E7c: velocity-predicted compact latent diffusion

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Change

E7c keeps the E7b architecture and replaces direct clean-latent prediction
with diffusion velocity prediction. The clean latent is recovered inside each
training and reverse-sampling step. This parameterization is well-conditioned
near terminal noise and changes neither the decoder nor the inference inputs.

## Result

The terminal-noise objective improved through step 3,000. The authoritative
four-sample full reverse audit on all 208 validation rollouts was:

| Metric | E7b clean-latent | E7c velocity |
|---|---:|---:|
| Soft first deformation RMSE / radius | **0.01720** | 0.01757 |
| Soft best-of-4 deformation RMSE / radius | **0.01641** | 0.01682 |
| Soft first direction cosine | 0.043 | **0.056** |
| Soft best-of-4 direction cosine | **0.113** | 0.109 |
| Soft amplitude / radius | 0.00746 | **0.00854** |
| Rigid false deformation / radius | **0.00077** | 0.00130 |
| Soft rebound / radius | **0.345** | 0.322 (target 0.340) |
| Penetrating point-frames | **0.003%** | 0.004% |

## Decision

Reject E7c as the balanced model. It modestly improves first-sample direction
and amplitude, but degrades spatial error, rigid preservation, rebound
calibration, penetration, and best-of-4 diversity. Retain E7b as the stronger
compact-latent result and E5 as the balanced deformation reference.

Checkpoint:
`runs/dino_soft_diffusion_v1/E7c_velocity_latent_diffusion_best.pt`

Test remained sealed.
