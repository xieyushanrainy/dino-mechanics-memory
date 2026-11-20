# Archived experimental code

These scripts reproduce failed or superseded experiments summarized in
`../../docs/archive/FAILED_EXPERIMENTS.md`. They are intentionally outside the
active `scripts/` directory, receive no compatibility guarantee, and must not
be used to assemble final architecture v4.

The archive includes old angular/contact stacks, unified SE(3) ablations,
learned soft experts, geometry/physical rigidity gates, superseded
material-routed deformation v1-v3 launchers, and the non-selected v4
incremental-GT ablation. Checkpoints and datasets were not deleted.

`dino_soft_diffusion_v1/` contains superseded mixed-diffusion entry points and
the rejected E16 consolidation. The selected E15d implementation and all
shared modules it imports remain active under
`../../experiments/dino_soft_diffusion_v1/`.

The old two-stage deformation curriculum launcher is retained here only for
provenance. The supported Stage-1-only reproduction path is
`../../scripts/train_deformation_stage1.csh`.
