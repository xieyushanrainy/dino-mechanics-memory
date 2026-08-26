# Documentation map

## Authoritative

- `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md`: standalone authoritative
  architecture, including physical-trunk training, routing, every deployed
  layer, causal multi-bounce loss, training/inference and selected evidence.
- `RIGID_MULTIBOUNDARY_DATASET_V2.md`: frozen floor/box dataset contract.

## Selected deformation reference

- `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md`: selected causal-only
  multi-bounce design and checkpoint contract.
- `../scripts/train_material_routed_deformation_multibounce_v4.csh`: selected
  causal-v4-only training launcher.
- `../scripts/train_material_routed_deformation_interaction_ablation_v4.csh`:
  fresh-training headless-interaction and parameter-free direct-context
  necessity controls. These preserve the selected V4 router, memory, causal
  clock and deformation loss; they are experiments, not selected architecture.

`STAGE1_DEFORMATION_WORKING_CHECKPOINT.md` is retained as earlier anti-collapse
research evidence rather than the current selected design.

## Historical deformation development

Superseded methodology is under `archive/`; obsolete material-routed launchers
are under `../archive/experimental_code/scripts/`. They are not active entry
points.

The supported runtime path is: frozen global trunk -> DINO-only v3 gate -> V3
linear rigid correction for confident rigid objects, or frozen-global
pass-through for soft/uncertain objects. No angular or learned soft corrector is
part of architecture v4. Soft/uncertain deformation uses the deterministic
amplitude-aware multi-bounce COM clock described in the authoritative document.

Historical designs and failed experiments are under `archive/`. Code needed
only to reproduce those experiments is under `../archive/experimental_code/`.
The detailed deformation failure ledger is
`archive/DEFORMATION_FAILED_EXPERIMENTS.md`.
