# Experiment index

This page separates selected models from research history. Start with the
selected architecture documents; use the archive only when tracing how a
decision was reached.

## Selected models

- [`FINAL_DIFFUSION_ARCHITECTURE_V1.md`](FINAL_DIFFUSION_ARCHITECTURE_V1.md) —
  **E15d, current mixed rigid/soft diffusion winner.**
- [`REALISTIC_RIGID_DIFFUSION_C1_WINNER_V1.md`](REALISTIC_RIGID_DIFFUSION_C1_WINNER_V1.md) —
  C1/B4 realistic rigid floor/box model and selector.
- [`MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md`](MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md) —
  deterministic material-routed regression model.
- [`DINO_SOFT_DIFFUSION_E15_DYNAMIC_PRESSURE.md`](DINO_SOFT_DIFFUSION_E15_DYNAMIC_PRESSURE.md) —
  detailed E15a--E15e experiment record and E15d selection evidence.

## Supporting datasets and audits

- [`RIGID_MULTIBOUNDARY_DATASET_V2.md`](RIGID_MULTIBOUNDARY_DATASET_V2.md) —
  floor/box dataset and sealed-split contract.
- [`REALISTIC_SUPPORT_CONSENSUS_C1_AUDIT_V1.md`](REALISTIC_SUPPORT_CONSENSUS_C1_AUDIT_V1.md) —
  selected rigid consensus audit.
- [`REALISTIC_BOX_TEST_RENDER_AUDIT_V1.md`](REALISTIC_BOX_TEST_RENDER_AUDIT_V1.md) —
  realistic render/test provenance.
- [`DINO_SOFT_DIFFUSION_E15_DYNAMIC_PRESSURE.md`](DINO_SOFT_DIFFUSION_E15_DYNAMIC_PRESSURE.md) —
  208-episode validation audit; test remains sealed.

## Experiment families

- Rigid diffusion and learned contact mechanics: `*_DIFFUSION_*`,
  `MECHANICS_*`, `IMPULSE_*` and `NET_WRENCH_*` documents in this directory.
- Generic boundaries and object interaction: `KUBRIC_GENERIC_BOUNDARY_*`,
  `MULTI_OBJECT_*` and `OBJECT_COLLISION_*`.
- Realistic floor/box support and ranking: `REALISTIC_FLOOR_*`,
  `REALISTIC_BOX_*`, `REALISTIC_SUPPORT_*` and `SUPPORT_AWARE_*`.
- Rotation and distributional investigations: `ROTATION_*`, `PLAN_V2_*`,
  `PLAN_V3_*`, `STEP*`, `E*_*.md` and `DISTRIBUTIONAL_*`.
- Earlier staged deformation: `STAGE*`, `ROUND2_*`, `OVERNIGHT_*` and
  `ARCHITECTURE_REVAMP_V1.md`.

## Archived mixed-diffusion sequence

[`archive/dino_soft_diffusion_v1/`](archive/dino_soft_diffusion_v1/) contains:

- E0--E14 plans, ablations and intermediate results;
- the original E0--E16 chronological ledger;
- the E16 consolidation plan, architecture and rejection record.

The corresponding inactive code is under
[`../archive/experimental_code/dino_soft_diffusion_v1/`](../archive/experimental_code/dino_soft_diffusion_v1/).
Shared modules still required by E15d remain in the active experiment package.
