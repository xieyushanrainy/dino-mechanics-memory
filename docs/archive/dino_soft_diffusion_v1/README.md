# Archived mixed rigid/soft diffusion experiments

This directory preserves the E0--E14 development sequence and the rejected
E16 consolidation. The current selected model is E15d, documented in
[`../../FINAL_DIFFUSION_ARCHITECTURE_V1.md`](../../FINAL_DIFFUSION_ARCHITECTURE_V1.md).

## Contents

- [`EXPERIMENT_LEDGER_E0_E16.md`](EXPERIMENT_LEDGER_E0_E16.md): original
  chronological ledger and per-experiment metrics.
- `DINO_SOFT_DIFFUSION_E0_*` through `DINO_SOFT_DIFFUSION_E14_*`: the audits,
  representation studies, coupled generation, selectors and contact-mechanics
  experiments that led to E15d.
- `DINO_SOFT_DIFFUSION_E16_*` and
  [`FINAL_CONSOLIDATED_DIFFUSION_ARCHITECTURE_V1.md`](FINAL_CONSOLIDATED_DIFFUSION_ARCHITECTURE_V1.md):
  the attempted single-checkpoint consolidation.

## Why E16g is rejected

E16g removed the C1/E1b generative path prior and the E10a2 graph-refiner
checkpoint, replacing residual refinement with direct joint generation. It
passed the original aggregate parity gates, but the audit hid behaviour that
was clear in matched non-oracle renders:

- the soft examples lost most or all of E15d's rebound;
- floor clearance was visibly worse, including floating/contact failures;
- E16g's validation COM RMSE was 0.5510 radii versus 0.5355 for E15d;
- patch-area ratio was 3.2222 versus 2.9457; and
- contact recall was 0.8875 versus 0.9152.

E16g improved some aggregate quantities, including rotation error and rigid
deformation leakage. Those gains do not compensate for losing the central
mixed-material dynamics. E15d is therefore the winner and E16g remains a
negative result about removing the calibrated path/deformation priors too
aggressively.

Archived documents may contain their original point-in-time selection wording.
The banner at the top of each file and this index state the final decision.
