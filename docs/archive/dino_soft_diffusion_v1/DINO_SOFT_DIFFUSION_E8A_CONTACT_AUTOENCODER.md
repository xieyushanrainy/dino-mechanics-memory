# E8a: contact-centred deformation autoencoder

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Question

Can the compact E7a deformation representation be decoded in a contact-centred
coordinate system without losing its held-out reconstruction quality?

E8a borrows the deformation bank's useful inductive bias—source points,
deformation, contact identity, and event phase are represented together—but
does not restore retrieval, templates, or a material gate.

## Method

For each recorded validation frame, a soft floor-contact patch is constructed
from the rigid surface geometry, recorded pose, frame-level contact label, and
floor plane.  It does **not** inspect the deformation target.  The patch defines:

- a canonical contact anchor and point-to-anchor offsets;
- a rotation-dependent floor normal in the object's canonical frame;
- a smooth spatial contact kernel; and
- contact-active timing.

The 24-channel trajectory autoencoder receives these features.  Its decoder
predicts an unconstrained residual deformation plus a scalar displacement along
the contact-normal kernel.  The resulting point field is masked and
zero-centred exactly as in E7a.  E1b remains the protected path model.

This is an oracle-contact **representation** experiment.  Its latent is encoded
from the target deformation, and its contact frame uses the recorded future
pose/contact.  It is not deployable inference.

## Result

Training used the same 976 balanced training rollouts; selection used all 208
UID-disjoint validation rollouts.  Test remained sealed.

| Validation reconstruction metric | E7a | E8a step 3,000 |
|---|---:|---:|
| Soft deformation RMSE / radius | 0.00976 | **0.00976** |
| Soft amplitude fraction | 0.856 | **0.856** |
| Soft direction cosine | **0.782** | 0.774 |
| Rigid false deformation / radius | 0.00068 | **0.00050** |
| Predicted contact-kernel energy | not measured | 0.0439 |
| Target contact-kernel energy | not measured | 0.0360 |

The selection objective improved at every 500-step checkpoint.  E8a therefore
converged rather than failing early.

## Interpretation and decision

The contact-centred coordinate system preserves the compact representation
ceiling and improves rigid leakage, but does not improve deformation direction
when the latent is already encoded from the target.  It is retained as a
feasible interface for the generative experiment, not as a replacement for E7a
on reconstruction direction.

The target assigns only 3.6% of its total trajectory deformation energy to the
broad event-local contact kernel.  A hard rule that the contact point must have
the largest displacement would therefore misrepresent this dataset.  Subsequent
experiments should use contact location and normal as conditioning and apply
only a soft locality prior.

Next, E8b replaces recorded contact identity/timing with an observation/path-
conditioned contact predictor and measures both contact accuracy and the
degradation in deformation reconstruction.

Checkpoint:
`runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt`
