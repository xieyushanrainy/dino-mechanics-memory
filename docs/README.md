# Documentation map

## Authoritative

- `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V2.md`: final material-routed
  pre-deformation architecture and deformation handoff.
- `RIGID_MULTIBOUNDARY_DATASET_V2.md`: frozen floor/box dataset contract.

The supported runtime path is: frozen global trunk -> DINO-only v3 gate -> V3
linear rigid correction for confident rigid objects, or frozen-global
pass-through for soft/uncertain objects. No angular or learned soft corrector is
part of architecture v2.

Historical designs and failed experiments are under `archive/`. Code needed
only to reproduce those experiments is under `../archive/experimental_code/`.
