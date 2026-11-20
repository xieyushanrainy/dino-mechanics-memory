# Archived mixed-diffusion code

These files are standalone trainers, evaluators, rankers, model variants and
render helpers for superseded E0--E14 experiments and the rejected E16
consolidation. They are retained for provenance and are not active entry
points.

The selected E15d implementation remains in
`../../../experiments/dino_soft_diffusion_v1/`. Shared modules imported by
E15d were deliberately left there, even when they originated in an earlier
experiment. This keeps the winning model reproducible while removing unused
entry points from the active package.

Some archived scripts use their original relative imports and may require path
adjustments before replay. Checkpoints and run artifacts were not deleted.
