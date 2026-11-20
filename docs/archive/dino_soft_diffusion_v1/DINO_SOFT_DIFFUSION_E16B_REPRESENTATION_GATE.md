# E16b: from-scratch representation and overfit gate

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-21
- Verification Status: VERIFIED on the UID-disjoint validation split and a
  separate small-set optimization diagnostic
- Version Label: E16b

## Question

Can the deformation representation and direct 49-channel denoiser learn from
random initialisation, without E8a, E10a2, or a generative path prior?

## Full-data representation result

The embedded contact-centred codec trained for 3,000 steps on all 976 training
episodes and was measured on all 208 UID-disjoint validation episodes.

| Metric | Gate | E16b step 3,000 | Old E10a2 |
|---|---:|---:|---:|
| Soft deformation RMSE / radius | — | **0.00955** | 0.00967 |
| Soft direction cosine | >= 0.70 | **0.788** | 0.779 |
| Rigid leakage / radius | <= 0.0015 | **0.000317** | 0.00051 |

The codec continued improving through step 3,000.  It matches or improves the
old two-checkpoint E8a + E10a2 representation while using one simpler embedded
codec.

## Direct-denoiser optimization diagnostic

A separate 32-episode balanced run (16 soft, 16 rigid) tested optimization of
the newly direct denoiser.  This tiny subset is intentionally unsuitable for
generalization claims.  Its joint physics loss fell from the fresh-model range
of 5.75--6.31 to 2.12 at step 100, a reduction greater than 60%, and remained
below the fresh-model range through step 500.  The later stochastic checkpoints
rose to 3.32 because each logged value is one newly sampled batch/noise level;
E16c therefore adds deterministic validation rather than selecting on a single
training batch.

## Decision

Pass E16b.  The removed E10a2 graph refiner is not needed to preserve the
representation ceiling, and the direct denoiser is trainable without B4/E1b.
Proceed to full-data training with deterministic denoising validation and
matched full reverse audits.

Artifacts:

- `runs/dino_soft_diffusion_v1/E16b_representation.json`;
- `runs/dino_soft_diffusion_v1/E16b_representation_final.pt`;
- `runs/dino_soft_diffusion_v1/E16b_overfit.json`.
