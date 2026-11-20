# E8c: predicted-contact compact latent diffusion

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Question

Does feeding predicted contact activation, surface location, and local boundary
normal into every denoising step make detailed deformation direction
identifiable from terminal noise?

## Architecture

E8c freezes the protected E1b path generator, the E8a contact-centred
autoencoder, and the corrected E8b contact predictor.  A new 24-channel latent
denoiser receives, for every future frame:

- the noisy deformation latent;
- E1b's current clean path estimate;
- predicted contact activation;
- predicted canonical contact anchor; and
- the rotation-dependent floor normal in canonical coordinates.

The frozen decoder receives the full predicted surface-contact distribution.
Inference uses the observed point mask, a null support plan, and ordinary
unguided sampling.  It uses no material, contact, deformation, or target-
validity oracle.

## Training result

The balanced terminal-noise selector retained step 2,500.  Its one-step
diagnostic reached 0.088 direction cosine, 24.9% target amplitude, 0.01584 RMSE,
and 0.00069 rigid false deformation.  These diagnostics authorized the full
reverse audit but are not the final result.

## Full reverse audit

Four samples were generated for every one of the 208 UID-disjoint validation
rollouts.  Test remained sealed.

| Metric | E7b compact latent | E8c predicted contact |
|---|---:|---:|
| Soft first RMSE / radius | **0.01720** | 0.01765 |
| Soft best-of-4 RMSE / radius | **0.01641** | 0.01669 |
| Soft first direction cosine | **0.043** | 0.040 |
| Soft best-of-4 direction cosine | **0.113** | 0.100 |
| Soft amplitude / radius | 0.00746 | **0.00810** |
| Target amplitude / radius | 0.01555 | 0.01555 |
| Rigid false deformation / radius | **0.00077** | 0.00134 |
| Penetrating point-frames | **0.003%** | 0.014% |

## Decision

Reject E8c as a generative improvement.  Contact-centred conditioning is
learnable and nearly lossless in reconstruction, but contact inferred from a
sampled path does not select the recorded spatial deformation mode.  It also
degrades rigid leakage and penetration relative to E7b.

The next diagnostic is E8d: supply oracle contact identity, timing, and local
normal to latent diffusion.  If full reverse direction still fails, contact
location is not the missing information; the remaining uncertainty lies in how
deformation propagates through the material and hidden object geometry.

Checkpoint:
`runs/dino_soft_diffusion_v1/E8c_contact_latent_diffusion_best.pt`

Audit:
`runs/dino_soft_diffusion_v1/E8c_contact_latent_sample_audit.json`
