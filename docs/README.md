# Documentation map

## Authoritative

- `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V2.md`: final material-routed
  pre-deformation architecture and deformation handoff.
- `RIGID_MULTIBOUNDARY_DATASET_V2.md`: frozen floor/box dataset contract.

## Working deformation reference

- `STAGE1_DEFORMATION_WORKING_CHECKPOINT.md`: the current visible,
  anti-collapse deformation checkpoint, its architecture, balanced dataset,
  loss changes, experiment lineage, metrics, and remaining oracle-gate limits.
- `../scripts/train_deformation_stage1.csh`: the only supported deformation
  training/resume launcher.

This is a deformation research reference rather than a replacement for the
authoritative material-routed pre-deformation architecture above.

## Material-routed deformation training

- `MATERIAL_ROUTED_DEFORMATION_V1.md`: complete layer-by-layer methodology,
  losses, training protocol, inference composition, provenance contract, and
  current deployment limitations for the material-routed deformation path.
- `../scripts/train_material_routed_deformation_v1.csh`: trains freshly
  initialized interaction and memory-first deformation layers on pure-soft
  examples downstream of the frozen authoritative router. Confident-rigid
  routes retain the V3 linear result and bypass deformation; soft and uncertain
  routes start from the frozen-global pass-through pose. The run uses a
  120-epoch safety cap, reduces learning rate after three non-improving
  validation epochs, and stops after 20 non-improving checkpoint selections.
- `../scripts/train_material_routed_deformation_mvp_v1.csh`: pure visual
  deformation redesign. It replaces ground-truth vector/amplitude/direction
  supervision with a 5%-radius causal COM/floor envelope plus weak temporal
  and graph smoothness; contact correction remains out of scope.
- `../scripts/train_material_routed_deformation_directional_mvp_v1.csh`:
  fresh soft-path training that retains the causal envelope and adds
  floor-facing inward compression, outward restoration velocity,
  pre-impact/terminal zeroing, and a tolerant no-expansion strain cap. It does
  not initialize from the causal-envelope checkpoint.

The supported runtime path is: frozen global trunk -> DINO-only v3 gate -> V3
linear rigid correction for confident rigid objects, or frozen-global
pass-through for soft/uncertain objects. No angular or learned soft corrector is
part of architecture v2.

Historical designs and failed experiments are under `archive/`. Code needed
only to reproduce those experiments is under `../archive/experimental_code/`.
The detailed deformation failure ledger is
`archive/DEFORMATION_FAILED_EXPERIMENTS.md`.
