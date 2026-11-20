# E16: single-checkpoint consolidation plan

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan, run, and validate
- Origin Date: 2026-10-21
- Verification Status: VERIFIED by E16g
- Version Label: E16

## Objective

Replace the accumulated E15 checkpoint chain with one trainable artifact.  The
only permitted upstream learned dependency is the non-generative GNN trunk at
`runs/plan_v3/seed_armA.pt`, whose cached 128-dimensional `physical_hidden`
feature is already stored in `mixed_floor_cache.pt`.

The final checkpoint must contain everything needed after that feature:

1. direct joint diffusion of rigid path, contact state, deformation latent,
   contact-patch moments, and impulse;
2. the contact-centred point-deformation encoder/decoder;
3. pointwise pressure decoding from current pose-to-floor geometry; and
4. same-step pressure/wrench feedback into path and patch state.

It must not load B4, E1b, E8a, E10a2, E10e, E13a, E15c, or E15d during
initialisation or inference.

## Simplification decisions

- Remove the frozen B4/E1b generative path prior.  The denoiser predicts the
  complete clean state directly from the noisy state, trunk feature, DINO, and
  boundary tokens.
- Remove the E10a2 residual graph refiner.  It improved oracle reconstruction
  direction only from 0.774 to 0.779, while adding another frozen checkpoint.
  The retained contact-centred decoder already receives pointwise DINO and
  contact-relative coordinates.
- Remove the null support-plan input.  Boundary geometry is represented by the
  observed point cloud and a masked, unordered set of plane tokens.
- Train the deformation codec first inside the same run, then train the joint
  diffusion model and fine-tune the decoder.  Only a self-contained final
  checkpoint is exported.

## Experiments and gates

### E16a — dependency and resource gate

- instantiate on MPS;
- assert that the only external learned dependency recorded in the artifact is
  `runs/plan_v3/seed_armA.pt`;
- run forward/backward and a short reverse chain without NaNs;
- measure trainable parameters, peak memory, and projected runtime.

### E16b — from-scratch representation and overfit gate

- train the embedded contact-centred deformation codec from random
  initialisation;
- require held-out soft direction cosine at least 0.70 and rigid leakage at
  most 0.0015 radii;
- require a 16-example joint-diffusion overfit run to reduce its clean-state
  loss by at least 50%.

### E16c — full unified training

Train on all 976 training episodes and select only on the 208 UID-disjoint
validation episodes.  The sealed test set remains untouched.  Compare matched
30-step reverse sampling with balanced E15d step 50.

Primary parity envelope:

| Validation metric | E15d | E16 acceptance |
|---|---:|---:|
| COM RMSE / radius | 0.5355 | <= 0.59 |
| Rotation error | 54.67 deg | <= 60 deg |
| Contact F1 | 0.9299 | >= 0.91 |
| Patch-area ratio | 2.9457 | <= 3.25 |
| Pressure-centre error / radius | 0.5686 | <= 0.63 |
| Soft deformation direction | 0.0619 | >= 0.055 |
| Rigid deformation leakage / radius | 0.001351 | <= 0.0015 |

If a gate fails, diagnose whether the failure is representation, direct path
generation, or reverse-process exposure.  Change one cause at a time and make
one commit per completed experiment.

## Integrity constraints

- no oracle future contact at inference;
- no deterministic pose projection;
- no material label as an input;
- no sealed-test access;
- no checkpoint-chain distillation;
- report both ordinary denoising and full reverse sampling.
