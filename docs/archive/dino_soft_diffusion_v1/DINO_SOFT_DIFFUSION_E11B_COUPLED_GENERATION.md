# E11b: joint path, contact, and deformation diffusion

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-16
- Verification Status: VERIFIED on the UID-disjoint validation split
- Version Label: E11b

## Question

Does a shared reverse-diffusion state resolve the path/contact/deformation mode
disagreement that limited E10e?

## Architecture

E11b jointly denoises three synchronized temporal variables:

- the six-channel rigid path token;
- a seven-channel contact state containing activation, canonical surface anchor,
  and local contact normal;
- the 24-channel E8a deformation trajectory latent.

At every reverse step, one temporal residual network sees all three noisy
variables.  It also receives the frozen E1b clean-path proposal, boundary/trunk
condition, and global observed DINO.  A zero-initialized path-residual head
starts exactly at E1b but can learn corrections informed by the shared contact
and deformation state.  The generated contact anchor is deterministically
converted to a soft surface patch, then E10a2 decodes the generated deformation
latent over the point graph.  This conversion does not move or project points.

Training uses recorded path, geometric contact, and deformation only as target
supervision.  Inference starts all three states from noise and uses no recorded
future, material label, contact, or projection.

## Result

The model trained for 2,500 steps on local MPS in 21.6 minutes.  The registered
combined denoising objective selected step 2,500.

| Four-sample full reverse validation | E10e independent | E11b joint |
|---|---:|---:|
| Soft first direction cosine | 0.043 | **0.054** |
| Soft best-of-4 direction cosine | 0.105 | **0.118** |
| Soft first RMSE / radius | 0.01784 | **0.01663** |
| Soft best-of-4 RMSE / radius | 0.01681 | **0.01607** |
| Soft amplitude / radius | **0.00872** | 0.00631 |
| Rigid false deformation / radius | 0.00115 | **0.00075** |
| Contact F1 | 0.790 | **0.917** |
| Contact anchor error / radius | 0.496 | **0.453** |

## Interpretation and decision

Joint diffusion works.  It improves first-sample and best-of-four deformation
direction, spatial error, rigid suppression, contact timing, and contact anchor
localization.  This is stronger evidence than the E11a ranker because the gain
occurs before candidate selection.

The shared model is conservative: deformation amplitude drops by 28% relative
to E10e, and generated soft rebound is 0.180 radii versus E10e's 0.238 and the
recorded 0.340.  The next experiment should fine-tune this checkpoint with a
soft amplitude-matching objective while retaining all joint-state losses.  It
must preserve the E11b direction, RMSE, contact F1, and rigid leakage gains.

Artifacts:

- `runs/dino_soft_diffusion_v1/E11b_coupled_generation.json`
- `runs/dino_soft_diffusion_v1/E11b_coupled_generation_best.pt`
