# Prompt for the next chat context

Work in:

```text
/Users/yushanxie/workspace/cgvi/term3/dino-mechanics-memory
```

Lab location:

```text
/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
```

## Read first, in order

1. `docs/OFFICIAL_RIGID_PATH_HANDOVER.md`
2. `docs/RIGID_MULTIBOUNDARY_DATASET_V2.md`
3. `data/manifests/rigid_multiboundary_v2.json`
4. `config/rigid_multiboundary_v2.json`
5. `scripts/train_official_rigid_multiboundary.csh`
6. `src/dino_mechanics_memory/realistic_dataset.py`
7. `src/dino_mechanics_memory/floor_boundary_graph.py`
8. `src/dino_mechanics_memory/model.py`
9. `src/dino_mechanics_memory/contact_corrector.py`
10. `src/dino_mechanics_memory/training.py`
11. `docs/MEMORY_FIRST_ARCHITECTURE.md`
12. `src/dino_mechanics_memory/memory.py`
13. `src/dino_mechanics_memory/bank_builder.py`

## Frozen multi-boundary rigid result

The authoritative rigid dataset is
`data/manifests/rigid_multiboundary_v2.json`, not the historical
`external_force_v1.json` path. It combines paired floor and six-plane box
trajectories from the realistic and packaged-soft roots. The frozen split has:

| Split | Soft-inclusive | Pure rigid | Total |
|---|---:|---:|---:|
| Train | 99 | 99 | 198 |
| Validation | 13 | 13 | 26 |
| Sealed test | 12 | 12 | 24 |

Every UID remains in one split, has paired floor/box environments and retains
at least six clean force paths per environment. The global sampler is balanced
1:1 by cohort and 1:1 by environment; linear/angular correctors train only on
pure-rigid UIDs. `boundary_top_k=3` covers floor-wall-wall corners. Boundaries
are inward-facing, shared-weight and permutation-invariant.

Seed 42 of `runs/official_rigid_multiboundary_v2/` is complete:

```text
global/seed42/best.pt                 shared global + weighted Kabsch
linear_contact/seed42/best.pt         frozen-global linear correction
angular_contact/seed42/best.pt        frozen-global/linear angular correction
```

All completed stages have `latest.pt`, `history.json`, `best.pt` and
`complete.json`. Validation reports are under the corresponding corrector
directories. Do not overwrite this run. Seed 123 status must be checked before
claiming a two-seed completed result.

## Visualization

The local site is `visualisation/`, served at:

```text
http://localhost:3000/multiboundary
```

It supports global, linear and angular trajectory views, prediction-only mode,
ground-truth comparison, and transparent floor/wall/ceiling boundaries. The
current export includes representative train/validation/test scenes. Test data
may be loaded only through the explicit visualization export flag and must not
enter training, validation, debugging decisions, checkpoint selection or loss
design:

```bash
PYTHONPATH=src python visualisation/scripts/export_rigid_multiboundary_preview.py \
  --dataset new_datasets --run runs/official_rigid_multiboundary_v2 \
  --objects-per-split 3 --include-test
```

Omit `--include-test` for the default sealed-test-free preview.

## Current task: deformation validation and training design

The user is validating deformation design and intends to start deformation
training from the official multi-boundary checkpoint. Start from the frozen
seed-42 global checkpoint above and preserve the following constraints:

1. The causal interaction encoder must consume the selected **corrected** rigid
   trajectory, not the raw shared-global trajectory. This integration is now
   implemented by `SelectedRigidPath`, but has not yet been used for an
   official deformation run.
2. The corrected trajectory must remain causal. The global, linear and angular
   checkpoints must be frozen and hash-protected when used as upstream stages.
3. Deformation data, interaction training and memory-bank construction need a
   separate versioned manifest/run. Do not modify the frozen rigid manifest or
   overwrite `official_rigid_multiboundary_v2`.
4. Keep material/family categories audit-only. They are never model inputs.
5. Keep retrieval training-only and leave-one-UID-out. DINO remains a semantic
   retrieval key, not a mechanics/stiffness estimate.
6. Do not use sealed-test samples in model or loss decisions. Visualization is
   the sole explicit exception and is evaluation-only.

The original angular corrector reduces rotation error but can induce visible
floor floating through its penetration projection. The fresh rest-aware
corrector experiment is separate:
`scripts/train_rigid_contact_rest_from_global.csh`. Do not silently substitute
that experimental checkpoint for the official v2 stage.

The corrected-rigid-to-causal-interaction interface is implemented and tested.
The next task is to define the deformation data cohort and training launcher
without launching a run until the user reviews it.
