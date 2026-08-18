# Official rigid-path training handover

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

### Important integration boundary

The current interaction and Memory-first code consumes the raw shared-global
rigid trajectory. It does not yet consume the selected Gaussian-linear plus
angular-corrected rigid trajectory. The next context must not silently claim
that the official corrected rigid path is already connected to deformation.
When deformation work is explicitly resumed, inspect and resolve this interface
while preserving causal inference and frozen-stage protection.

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
