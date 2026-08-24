# DINO Mechanics Memory

Standalone implementation of the selected material-routed causal motion path
and successful directional Memory-first deformation v2.

## Final architecture v2

The supported pre-deformation path is:

1. frozen shared global physical trunk;
2. frozen object-level DINO-only v3 material gate;
3. frozen V3 linear contact correction for confident rigid objects;
4. frozen-global pass-through for soft or uncertain objects.

There is no deployed angular corrector and no learned soft expert. The causal
interaction and deformation layers are trained from random initialization on
the routed soft path. The selected deformation checkpoint uses a deterministic
routed-COM phase clock, 5%-radius causal envelope, inward compression, outward
restoration velocity, conditional terminal restoration, and a tolerant
no-expansion constraint. See
[`docs/MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V2.md`](docs/MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V2.md).

Selected deformation artifact and launcher:

```text
runs/material_routed_deformation_directional_mvp_v2/seed42/best.pt
scripts/train_material_routed_deformation_directional_mvp_v2.csh
```

## Dataset

The frozen floor/box data contract, exclusions, split rules and audit outputs
are documented in
[`docs/RIGID_MULTIBOUNDARY_DATASET_V2.md`](docs/RIGID_MULTIBOUNDARY_DATASET_V2.md).
The sealed test split must not be loaded during training, calibration,
debugging or checkpoint selection.

## Supported launchers

```csh
# Train/resume the V3 linear-only rigid expert (seed 42 by default).
csh -f scripts/train_final_rigid_linear_v2.csh [dataset_root] [42|123|all]

# Train/resume the DINO-only gate and validate the routed path.
csh -f scripts/train_final_material_router_v2.csh [dataset_root]
```

Both launchers preserve the frozen global checkpoint and resume from atomic
stage state. Dataset preparation and audit scripts remain in `scripts/`.

## Environment and verification

```csh
csh -f scripts/create_lab_venv.csh
setenv PYTHONPATH src:scripts
python -m dino_mechanics_memory.cli audit data/manifests/rigid_multiboundary_v2.json
python -m pytest -q
```

Historical experiment documents live in `docs/archive/`; their inactive
launchers/evaluators are in `archive/experimental_code/scripts/`. Run artifacts
are retained as research evidence, not alternative production dependencies.
