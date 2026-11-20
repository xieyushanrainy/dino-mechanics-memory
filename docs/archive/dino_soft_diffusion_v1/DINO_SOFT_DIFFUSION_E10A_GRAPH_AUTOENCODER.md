# E10a: contact-rooted multiscale graph autoencoder

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-16
- Verification Status: VERIFIED on the UID-disjoint validation split
- Version Label: E10a

## Question

Can contact-seeded message passing over the object surface replace the pooled
point decoder and preserve enough spatial phase to represent detailed soft
deformation?

## Method

E10a constructs two deterministic canonical-space graphs over the 128 observed
surface points: eight nearest neighbours for local response and 24 neighbours
for wider object-scale propagation.  Every graph node receives canonical
position, pointwise DINO, and the oracle-contact coordinate features used by
E8a.  Three graph blocks are applied before trajectory pooling, and four graph
blocks decode a 24-channel per-frame latent back to point displacement.

The contact condition uses recorded pose/contact only to measure the
representation ceiling.  It does not inspect the deformation target.  The
experiment is not deployable inference and does not use the sealed test split.

## Result

Training completed 3,000 steps on local MPS in 34.1 minutes.  The selection
objective reached its best value at the final checkpoint, so this is an
architectural failure rather than an optimization crash or premature plateau.

| Validation reconstruction metric | E8a contact latent | E10a graph |
|---|---:|---:|
| Soft deformation RMSE / radius | **0.00976** | 0.01477 |
| Soft amplitude fraction | **0.856** | 0.456 |
| Soft direction cosine | **0.774** | 0.327 |
| Rigid false deformation / radius | **0.00050** | 0.00092 |

## Interpretation and decision

The graph learns a stable deformation signal and preserves low rigid leakage,
but graph message passing does not recover spatial phase after the encoder's
global mean/maximum pooling.  It therefore fails the representation gate and
must not proceed to latent diffusion.

The justified iteration is E10a2: retain the proven E8a contact latent and add
a zero-initialized multiscale graph residual after its decoder.  This makes the
graph responsible only for contact-to-surface propagation and exactly matches
E8a before training.

Checkpoint:
`runs/dino_soft_diffusion_v1/E10a_graph_autoencoder_best.pt`

Metrics:
`runs/dino_soft_diffusion_v1/E10a_graph_autoencoder.json`
