# Archived experimental code

These scripts reproduce failed or superseded experiments summarized in
`../../docs/archive/FAILED_EXPERIMENTS.md`. They are intentionally outside the
active `scripts/` directory, receive no compatibility guarantee, and must not
be used to assemble final architecture v2.

The archive includes old angular/contact stacks, unified SE(3) ablations,
learned soft experts, geometry/physical rigidity gates, and deformation runs
trained against the pre-v2 rigid trajectory. Checkpoints and datasets were not
deleted.

The old two-stage deformation curriculum launcher is retained here only for
provenance. The supported Stage-1-only reproduction path is
`../../scripts/train_deformation_stage1.csh`.
