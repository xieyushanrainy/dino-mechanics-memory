# E7a: compact deformation trajectory autoencoder

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Hypothesis

E2--E6 diffuse 128 point trajectories independently and fail to select one
coherent spatial deformation mode from terminal noise. E7a tests the necessary
first condition for a lower-dimensional approach: can one compact continuous
trajectory latent reconstruct held-out soft deformation while leaving rigid
objects undeformed?

## Architecture

The encoder shares temporal weights across points, aggregates point features
into one 24-channel token per frame, and processes the entire trajectory. The
continuous decoder receives that latent, the clean normalized rigid path,
canonical point coordinates, and pointwise DINO, then predicts deformation for
any sampled point. It uses no material input, material gate, template lookup,
or deformation bank.

E7a is a representation experiment, not a generative result: its latent is
encoded from the target deformation. E7b must generate the latent from noise.

## Result

Training used the balanced 976-rollout training split. Selection used all 208
UID-disjoint validation rollouts; test remained sealed. The validation
objective improved through the scheduled step 3,000 checkpoint.

| Validation reconstruction metric | Step 500 | Step 3,000 |
|---|---:|---:|
| Soft deformation RMSE / radius | 0.01389 | **0.00976** |
| Soft amplitude fraction | 0.579 | **0.856** |
| Soft direction cosine | 0.452 | **0.782** |
| Rigid false deformation / radius | 0.00090 | **0.00068** |

## Decision

The compact latent passes the representation feasibility gate and improves
spatial coherence substantially over direct point diffusion. Proceed to E7b:
freeze this autoencoder, diffuse its per-frame latent jointly with the protected
E1b path, and judge only complete reverse samples from terminal noise.

Checkpoint:
`runs/dino_soft_diffusion_v1/E7a_latent_autoencoder_best.pt`
