# E16a: consolidated-model dependency and resource gate

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-21
- Verification Status: VERIFIED on a 64-train/16-validation smoke subset
- Version Label: E16a

## Question

Can the retained functions be instantiated, trained, and reverse-sampled as one
model without loading any generative or deformation checkpoint?

## Architecture under test

The model contains a direct 49-channel temporal denoiser:

- 6 rigid-path channels;
- 7 contact-active/anchor/normal channels;
- 24 deformation-latent channels; and
- 12 contact-patch covariance/centroid/impulse channels.

It conditions on the cached 128-D non-generative GNN-trunk feature, global
DINO, and a masked set encoding of the boundary planes.  Its same state dict
also contains the contact-centred point deformation codec, dynamic pointwise
pressure decoder, and mechanics-feedback layer.

## Result

The local MPS smoke test completed two codec and two diffusion updates in 8.2
seconds after data preparation.  Forward, backward, checkpoint save/load, and
the geometry/pressure feedback path were finite.

- parameters in the single artifact: 3,060,968;
- checkpoint size: 11.76 MiB;
- model state keys: 218;
- forbidden prior/intermediate state keys: 0;
- declared upstream learned dependency:
  `runs/plan_v3/seed_armA.pt` only;
- declared intermediate checkpoint dependencies: none;
- oracle inference: false;
- projection: false;
- sealed test used: false.

The measured update rate projects the planned 3,000-step codec warm-up and
6,000-step diffusion run to comfortably below 20 hours on local MPS, so the
lab queue is not justified at this gate.

## Decision

Pass E16a.  Proceed locally to the from-scratch representation and small-set
overfit gate.  No result from this smoke subset is a model-quality claim.

Artifacts:

- `runs/dino_soft_diffusion_v1/E16a_resource_smoke.json`;
- `runs/dino_soft_diffusion_v1/E16a_resource_smoke_final.pt`.
