# E9a: explicit contact coefficients plus residual latent

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Question

Can deformation be represented as explicit contact-normal compression, two
tangential components, spatial spread, and a smaller residual propagation
latent without losing soft deformation direction?

## Method

At each oracle-contact frame, E9a constructs a deterministic canonical contact
frame and fits three least-squares basis coefficients:

- inward/outward normal displacement;
- tangent-1 displacement;
- tangent-2 displacement.

An energy-weighted spread controls the radial contact kernel.  These four
values are removed from the target deformation.  A 16-channel trajectory
autoencoder represents the remaining deformation field.  Reconstruction adds
the sampled coefficient field and decoded residual.  Both components are
zero-centred and cannot change COM.

This is a representation experiment using recorded contact.  It is not a
generative or deployable result.

## Result

Training completed the planned 3,000 steps on 976 balanced training rollouts.
Selection used all 208 UID-disjoint validation rollouts; test remained sealed.

| Validation reconstruction metric | E8a | E9a step 3,000 |
|---|---:|---:|
| Soft deformation RMSE / radius | 0.00976 | **0.00952** |
| Soft amplitude fraction | 0.856 | 0.825 |
| Soft direction cosine | 0.774 | **0.793** |
| Rigid false deformation / radius | **0.00050** | 0.00293 |
| Energy explained by explicit basis | -- | 0.0167 |

## Decision

The explicit representation passes the soft reconstruction gate and slightly
improves direction and RMSE, but fails rigid preservation.  The local contact
basis explains only 1.67% of the complete trajectory energy; most deformation
is propagation through the object and remains in the residual latent.

Do not proceed directly to diffusion with this checkpoint.  E9a2 should
fine-tune the same representation with a stronger zero-deformation loss on
rigid examples.  Diffusion is authorized only if rigid leakage falls without
destroying the soft reconstruction advantage.

Checkpoint:
`runs/dino_soft_diffusion_v1/E9a_explicit_contact_autoencoder_best.pt`
