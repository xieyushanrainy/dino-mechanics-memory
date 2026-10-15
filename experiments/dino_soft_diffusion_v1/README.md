# DINO-conditioned soft trajectory diffusion v1

This experiment series extends the C1 rigid trajectory generator to mixed
rigid/soft floor interactions.  Material-family labels are used only to build
balanced splits and to report diagnostics.  They are never model inputs.

The protected reference is the C1 rigid stack documented in
`docs/REALISTIC_RIGID_DIFFUSION_C1_WINNER_V1.md`.  Every learned extension must
report both soft-body improvement and rigid-path regression.

## Sequence

1. **E0 — DINO/dynamics audit.** Test whether an object-level DINO descriptor
   predicts the cohort, rebound, settling, and deformation amplitude on
   UID-disjoint validation objects.
2. **E1 — protected path diffusion.** Freeze C1 and learn a zero-initialized,
   directly DINO-conditioned residual denoiser for the joint COM/rotation path.
3. **E2 — joint path/deformation diffusion.** Diffuse path tokens and compact
   deformation tokens together, then decode deformation with an implicit
   point-conditioned field.  There is no material gate or retrieval bank.
4. **E3 — high-noise generative refinement.** Correct the gap between ordinary
   denoising validation and full reverse sampling by emphasizing the initial,
   near-pure-noise diffusion steps.

The approved balanced floor-only manifest is
`data/manifests/deformation_pure_cohorts_v1_candidate.json`.  Test remains
sealed until an architecture has been selected on validation.
