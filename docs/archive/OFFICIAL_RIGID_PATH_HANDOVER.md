# Official rigid-path training handover

## Current authoritative state: multi-boundary v2

The earlier `official_rigid_path_v1` material below is historical context. The
authoritative rigid-path dataset, configuration, launcher and seed-42 result
are now the multi-boundary v2 artifacts described here.

### Frozen data contract

- Manifest: `data/manifests/rigid_multiboundary_v2.json`.
- Configuration: `config/rigid_multiboundary_v2.json` (`boundary_top_k=3`).
- Sources: paired `realistic_1k` / `realistic_1k_cube_colliders` and the
  packaged soft sources `v4_resimulation_runs_150_floor_only_packaged` /
  `v4_resimulation_runs_150_packaged` under `new_datasets/`.
- Every eligible UID has paired floor and box rollouts, with at least six of
  eight clean force paths retained in each environment. The audit quarantines
  bad rollouts, and two visually reviewed heavy offenders are excluded.
- Split counts are 99 soft-inclusive + 99 pure-rigid training UIDs, 13 + 13
  validation UIDs, and 12 + 12 sealed-test UIDs. UID variants never cross a
  split.
- The global stage is sampled 1:1 soft-inclusive/pure-rigid and 1:1
  floor/box. Linear and angular correctors use the pure-rigid cohort only.
- Floor scenes emit one inward plane; box scenes emit floor, four walls and a
  ceiling as six inward-facing planes. Boundary messages are shared and
  permutation-invariant; Kabsch uses minimum signed distance over active
  planes.
- Materials are audit/reporting metadata only, never model inputs.

The canonical manifest content hash is
`695419f292d0da1d3845d5f165ae708cb32438a714de76e1719cf491bf1dd4c1`.
The detailed audit and exclusions are in `data/audits/rigid_multiboundary_v2/`.

### Completed seed-42 checkpoint

`runs/official_rigid_multiboundary_v2/` is the completed seed-42 run:

```text
global/seed42/best.pt                 best validation 1.08780365, epoch 296
linear_contact/seed42/best.pt         best validation 0.85844201, epoch 36
angular_contact/seed42/best.pt        best validation 0.60419413, epoch 55
```

All three stages have `latest.pt`, `history.json` and `complete.json`.
The corresponding validation reports are `credibility_metrics.json` and
`rotation_metrics.json`. Seed 123 has not been represented as complete in this
local handover state.

The completed angular stage improves rigid post-contact rotation and point
error, but its original objective permits floor lift after its non-penetration
projection. On floor-only rigid validation, the original angular checkpoint
has a 23.67% false-floating rate versus 3.16% for the linear corrector. The
separate fresh-corrector experiment
`scripts/train_rigid_contact_rest_from_global.csh` is available to address
rest/sliding and projection lift, but is not part of the frozen v2 result.

### Local visualization workflow

The local viewer is `visualisation/` and serves `/multiboundary` on
`http://localhost:3000/multiboundary`. It renders global/Kabsch, linear and
angular predictions, prediction-only or comparison mode, and transparent
floor/wall/ceiling planes. It currently exports representative training,
validation and explicitly requested sealed-test scenes; test scenes are for
evaluation visualization only and must never influence training, validation,
model selection or loss design.

Refresh its payload with:

```bash
PYTHONPATH=src python visualisation/scripts/export_rigid_multiboundary_preview.py \
  --dataset new_datasets --run runs/official_rigid_multiboundary_v2 \
  --objects-per-split 3 --include-test
```

For the default non-test preview, omit `--include-test`. The test override is
explicit (`allow_sealed_test=True`) and is not enabled in training loaders.

### Deformation handoff boundary

Deformation design and training may now be validated from the completed
multi-boundary global checkpoint, starting with
`runs/official_rigid_multiboundary_v2/global/seed42/best.pt`.
`SelectedRigidPath` now executes global, Gaussian-linear and angular inference
in order and supplies the corrected trajectory to the causal interaction
encoder. Loading verifies matching seeds and the correctors' recorded upstream
hashes; deformation training freezes and protects the complete stack. The bank,
interaction stage and deformation reader remain a separate, versioned run.

## Decision

The selected pre-deformation model is the sequential **linear + angular**
contact stack. Visual inspection confirmed that it is more natural than the
linear-only result. The official run must preserve the exact successful order:

```text
shared global COM + integrated weighted Kabsch, trained from random weights
    -> freeze
Gaussian linear contact corrector
    -> freeze
separate contact-gated SO(3) angular corrector
```

The linear and angular correctors must remain separate. The joint Gaussian and
alternating balanced-joint experiments are not the selected model.

## Data and evaluation contract

- Dataset: `new_datasets/realistic_1k`.
- Manifest: `data/manifests/external_force_v1.json`.
- Config: `config/generic_boundary_default.json`.
- Train/validation/test UIDs remain frozen by the manifest.
- The sealed test split must not be loaded during training, validation,
  debugging or checkpoint selection.
- Family and material labels remain sampling/reporting metadata and are not
  model inputs.
- The global model retains the existing mixed rigid/soft-inclusive training
  population.
- Both contact-corrector stages retain the proven rigid-only training and
  checkpoint-selection population.
- Soft-object deformation and the mechanics bank are KIV. Do not change their
  existing implementation as part of this run.
- Do not train the interaction stage or deformation stage in this run.

## Exact successful recipe

### Stage 1: shared global COM and rotation

- Random initialization; do not initialize from an earlier checkpoint.
- Integrated weighted Kabsch produces a proper rotation matrix from learned
  pointwise motion evidence and confidence.
- Radius-normalized COM supervision weight: `1.0`.
- Direct pi-normalized SO(3) geodesic rotation supervision weight: `2.0`.
- AdamW learning rate: `2e-4`.
- Reduce-on-plateau patience: 5 epochs; factor: 0.5; minimum LR: `1e-6`.
- Gradient accumulation: 4.
- 120 UID-balanced draws per epoch.
- Official plateau policy: early stop after 30 consecutive validation epochs
  without improvement. The 300-epoch value is only a safety ceiling.

### Stage 2: Gaussian linear contact correction

- Load and hash-protect the matching-seed Stage-1 checkpoint.
- Train only the recurrent linear COM/velocity corrector.
- Weighted-Kabsch rotation remains frozen.
- Gaussian point-to-plane activation localizes the response around contact.
- Deterministic plane projection enforces non-penetration.
- Rigid-only training and validation selection.
- AdamW learning rate: `3e-4`; reduce-on-plateau patience: 3; factor: 0.5.
- 120 draws per epoch.
- Official plateau policy: early stop after 20 non-improving epochs. The
  150-epoch value is only a safety ceiling.

### Stage 3: separate angular contact correction

- Load and freeze the matching global and Gaussian linear checkpoints.
- Train only the contact-gated SO(3) angular residual.
- Reconstruct positions rigidly from corrected COM and corrected rotation.
- Rigid-only training and validation selection.
- AdamW learning rate: `3e-4`; reduce-on-plateau patience: 3; factor: 0.5.
- 120 draws per epoch.
- Official plateau policy: early stop after 20 non-improving epochs. The
  150-epoch value is only a safety ceiling.

## Evidence behind the decision

Downloaded seed-42 validation metrics were:

| Metric | Global | Linear only | Linear + angular |
|---|---:|---:|---:|
| Rigid post-contact point error | 0.6276 | 0.4682 | **0.4664** |
| Rigid post-contact rotation | 42.02 deg | 42.02 deg | **41.17 deg** |
| Rigid late rotation | 45.71 deg | 45.71 deg | **44.95 deg** |
| Rigid penetrating-frame rate | 49.3% | **0%** | **0%** |
| Rigid false-floating rate | 31.7% | **7.15%** | approximately preserved |
| Rigid false-rebound rate | 31.2% | **6.75%** | approximately preserved |

The angular improvement is numerically modest but was visibly more natural.
The Gaussian linear stage supplies the large credibility improvement; the
separate angular stage supplies the selected orientation refinement.

The joint alternatives were not promoted. Balanced joint reduced floating
slightly but worsened rigid COM and point accuracy and increased late angular
movement. Its gradient audit showed severe linear/angular scale imbalance and
frequent gradient conflict.

## Reproducibility and outputs

Run seeds 42 and 123 sequentially with:

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
mkdir -p runs/official_rigid_path_v1

nohup csh -f scripts/train_official_rigid_path.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/official_rigid_path_v1/console.log &

echo $! >! runs/official_rigid_path_v1/launcher.pid
tail -f runs/official_rigid_path_v1/console.log
```

Expected outputs for each seed are:

```text
runs/official_rigid_path_v1/global/seed*/best.pt
runs/official_rigid_path_v1/global/seed*/history.json
runs/official_rigid_path_v1/linear_contact/seed*/best.pt
runs/official_rigid_path_v1/linear_contact/seed*/history.json
runs/official_rigid_path_v1/linear_contact/seed*/credibility_metrics.json
runs/official_rigid_path_v1/angular_contact/seed*/best.pt
runs/official_rigid_path_v1/angular_contact/seed*/history.json
runs/official_rigid_path_v1/angular_contact/seed*/rotation_metrics.json
runs/official_rigid_path_v1/stage_timings.tsv
```

Every history row contains `epoch_seconds` and cumulative `elapsed_seconds`.
The consolidated launcher also records elapsed time for every stage and
evaluation in `stage_timings.tsv`.

The earlier downloaded seed-42 run took approximately 11 h 44 m for global,
47 m for linear correction and 1 h 35 m for angular correction. Those runs hit
their previous epoch caps, so the new plateau-based official run may take
longer.

## Guardrails for the next context

1. Do not replace the sequential linear + angular model with a joint corrector.
2. Do not unfreeze earlier stages during a later corrector stage.
3. Do not use identity rotation.
4. Do not load the sealed test split.
5. Do not build or train the deformation bank, interaction stage or deformation
   reader until explicitly requested.
6. Treat the 300/150 epoch values as safety ceilings; checkpoint selection and
   termination are validation-plateau driven.
7. Preserve matching seeds between global, linear and angular checkpoints.

## Deferred deformation strategy

This section records the retained deformation design for continuity. It is not
authorization to run it as part of the current official rigid-path job.

### Required stages after rigid-path selection

The retained deformation path has two later stages:

```text
selected causal rigid trajectory + frozen shared physical features
    -> causal interaction encoder
    -> mixed training-only mechanical bank retrieval
    -> Memory-first full canonical deformation reader
```

The interaction encoder consumes normalized reference geometry, a causally
predicted rigid trajectory, shared physical point features and boundary data.
It predicts a pointwise interaction latent, contact logits and one event-relative
time per frame. Ground-truth contact and event timing are auxiliary training
targets only; they are never inference inputs.

The Memory-first stage initializes the interaction encoder from the separate
interaction checkpoint, freezes and hash-protects the physical model, then
jointly fine-tunes the interaction encoder with the source encoder and memory
reader.

### Mechanical bank and retrieval contract

- The external-force bank contains all 120 permitted training UIDs: 80
  soft-inclusive and 40 rigid.
- It stores exactly three entries per UID for phases 2, 3 and 4. An absent phase
  is represented explicitly by an empty entry.
- The current builder deterministically uses rollout zero for each source UID.
- Each non-empty phase stores normalized reference coordinates, canonical
  deformation, contact and point-validity information.
- Mean valid-point DINO is L2-normalized and used only to retrieve the top three
  source UIDs.
- Training retrieval is leave-one-UID-out and validation retrieval draws only
  from training UIDs.
- DINO is not passed to the mechanical source encoder.
- Each source phase is compressed into 32 learned mechanical tokens.
- Predicted event-relative time interpolates the three phase-token sets.
- Query points attend to the interpolated tokens, and the post-retrieval reader
  predicts the complete canonical deformation.

There is no independent pre-memory deformation decoder, deformation base,
amplitude head, residual gate or direct mechanics-copy branch. The reader uses
query-only subtraction:

```text
deformation_normalized =
    tanh(decoder(query, attended_memory)
       - decoder(query, zero_memory))
```

Zero memory therefore produces exactly zero deformation. The result is scaled
by radius, masked and explicitly made zero-mean over valid points.

### Deferred deformation objective

For `realistic_1k`, Stage 3 uses the stabilized event deformation objective:

```text
event-stabilized deformation MSE
+ 0.01 * contact auxiliary loss
+ 0.05 * event-time auxiliary loss
```

The stabilization adds an energy floor based on 1% of object radius, preventing
near-zero rigid deformation energy from producing unbounded normalized losses.
Validation and checkpoint selection use only the primary deformation metric.
Family and material labels do not branch the model or loss.

### Corrected-rigid integration boundary

The interaction and Memory-first training code now consumes the selected
Gaussian-linear plus angular-corrected rigid trajectory through
`SelectedRigidPath`. The wrapper accepts only inference-time physical inputs;
the two correctors advance recurrently in prediction order. Its loader rejects
mismatched seeds and upstream hashes, and later stages freeze and hash-protect
the full stack. This interface is implemented but has not yet been exercised by
an official deformation run.

### Dataset findings that affect bank quality

The new dataset audit found a substantial genuine soft pool, but also two
important limitations:

- Among training UIDs, 37 objects are at least 50% solver-assigned soft and 26
  are fully soft. Soft-point fraction alone is insufficient: measured
  deformation varies widely even among fully soft objects.
- Ten of the 40 rigid training UIDs exceed 20% radius under the current
  object-level deformation measurement. These entries commonly contain
  multiple structural groups, so relative rigid-component motion can be
  misidentified as material deformation.

The DINO audits found that pooled DINO contains useful material-semantic signal
but almost no smooth deformation-scale or rigid/soft-mechanics signal. Pairwise
DINO distance versus deformation-scale difference had Spearman `0.012`, and
top-3 DINO deformation-scale prediction was worse than the constant training
median. DINO should therefore remain a semantic retrieval key, not a material
or stiffness estimate.

Before promoting an official deformation bank, audit genuine within-structure
soft deformation separately from relative motion between rigid structural
groups. Do not introduce family/material inference inputs to solve this; those
labels remain audit-only.

### Historical deformation result

The retained legacy Memory-first architecture achieved validation scores
`0.861646`, `0.962756` and `0.967313` for seeds 42, 123 and 456 respectively
(mean `0.930572`). It demonstrated non-zero deformation capacity but did not
beat the earlier causal V4 mean or the `0.7025` target, and seed instability
remains unresolved. Failed historical deformation branches remain evidence
only in `docs/FAILED_EXPERIMENTS.md`.
