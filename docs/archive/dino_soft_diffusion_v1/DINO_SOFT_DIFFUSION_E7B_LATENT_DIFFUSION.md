# E7b: compact deformation latent diffusion

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Change

E7b freezes the successful E7a autoencoder and the protected E1b path model.
It diffuses one 24-channel deformation token per frame, conditioned on the
current clean path estimate, the existing observation/contact condition, and
global DINO. Material labels remain training-sampler metadata only.

## Training result

The terminal-noise validation objective improved through step 3,000. At that
checkpoint, a single denoising pass from diffusion step 29 reached 0.117 soft
deformation direction cosine and 18% target amplitude. This was better than
the early checkpoints but far below E7a's 0.782 reconstruction ceiling.

## Full reverse audit

Four unguided samples were generated for all 208 UID-disjoint validation
rollouts with a null support plan and no material/contact oracle.

| Metric | E5 point diffusion | E7b compact latent |
|---|---:|---:|
| Soft first deformation RMSE / radius | 0.01904 | **0.01720** |
| Soft best-of-4 deformation RMSE / radius | 0.01853 | **0.01641** |
| Soft first direction cosine | 0.042 | 0.043 |
| Soft best-of-4 direction cosine | 0.057 | **0.113** |
| Soft amplitude / radius | **0.01113** | 0.00746 |
| Rigid false deformation / radius | 0.00108 | **0.00077** |
| Soft rebound / radius | 0.347 | **0.345** (target 0.340) |
| Penetrating point-frames | 0.015% | **0.003%** |

Generating the path first and then diffusing the latent produced effectively
the same result (first direction 0.044, best-of-4 0.112). Therefore evolving
path--latent coupling is not the bottleneck.

## Decision

E7b is a partial success. A compact latent produces better candidate diversity,
lower spatial error, lower rigid leakage, and less penetration, but an arbitrary
sample is not more aligned with the recorded deformation and its amplitude is
too small. Retain E5 as the balanced point-deformation reference until a latent
objective improves first-sample generation. E7c will test diffusion velocity
prediction, which is better conditioned near terminal noise than direct clean-
latent regression.

Checkpoint:
`runs/dino_soft_diffusion_v1/E7b_latent_diffusion_best.pt`

Test remained sealed.
