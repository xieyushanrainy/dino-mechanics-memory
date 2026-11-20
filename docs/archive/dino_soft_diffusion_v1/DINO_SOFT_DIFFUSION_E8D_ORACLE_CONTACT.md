# E8d: oracle-contact latent diffusion ablation

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Question

Is exact contact identity, timing, and orientation sufficient to resolve the
detailed deformation mode from diffusion noise?

## Method

E8d retains the E8c latent denoiser architecture but replaces predicted contact
with a diagnostic oracle constructed from the recorded future pose and contact
label.  It provides the surface patch, event timing, canonical anchor, and
rotation-dependent local floor normal.  The deformation latent is still sampled
from noise; the target deformation is not supplied to the denoiser.

World-space audit metrics use the generated E1b COM and rotation.  Recorded pose
is used only to define the oracle contact coordinate system.  This is an upper
bound, not a deployable model.

## Result

The terminal-noise selector improved monotonically through step 2,500.  The
matched four-sample audit covers all 208 UID-disjoint validation rollouts; test
remains sealed.

| Full reverse metric | E7b no explicit contact | E8c predicted contact | E8d oracle contact |
|---|---:|---:|---:|
| Soft first RMSE / radius | **0.01720** | 0.01765 | 0.01727 |
| Soft best-of-4 RMSE / radius | 0.01641 | 0.01669 | **0.01630** |
| Soft first direction cosine | 0.043 | 0.040 | **0.125** |
| Soft best-of-4 direction cosine | 0.113 | 0.100 | **0.186** |
| Soft amplitude / radius | 0.00746 | 0.00810 | **0.00904** |
| Rigid false deformation / radius | 0.00077 | 0.00134 | **0.00062** |

## Interpretation and decision

Oracle contact substantially improves both arbitrary-sample and best-of-four
deformation direction.  Contact is therefore a real missing signal, not merely
an interpretability device.

It is not sufficient by itself.  First-sample direction 0.125 remains far below
the E8a target-derived reconstruction ceiling of 0.774, and amplitude remains
58% of the target.  The unresolved part is how deformation propagates away from
the contact patch through material and hidden shape, plus disagreement between
the sampled path's contact face and the recorded future's contact face.

Retain E8d only as causal diagnostic evidence.  Do not use or present it as a
deployable checkpoint.

Checkpoint:
`runs/dino_soft_diffusion_v1/E8d_oracle_contact_latent_diffusion_best.pt`

Audit:
`runs/dino_soft_diffusion_v1/E8d_oracle_contact_latent_sample_audit.json`
