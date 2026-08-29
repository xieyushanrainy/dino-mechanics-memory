# PhysTrace test-time generalisation and stress-test execution plan

## Purpose

Implement and run three inference-only tests of the selected PhysTrace V4
pipeline on the sealed test split:

1. appearance intervention through controlled mesh retexturing and regenerated
   point-aligned DINO features;
2. boundary intervention by moving the supplied floor or box planes; and
3. autoregressive rollout by repeatedly using generated frames as the next
   two-frame observation.

The primary deliverable is auditable visual evidence, supported by compact
diagnostic measurements. Select three test UIDs from the soft family and three
from the rigid family. For every selected UID, evaluate four retained force
paths in both the floor and box settings. This gives the common base matrix:

```text
6 UIDs x 2 environments x 4 paths = 48 base cases
```

Intervention conditions multiply this base matrix. Do not silently reduce the
matrix. Record any unavailable or failed case with its reason.

This document records explicit authorization from the project owner to open the
sealed test split for this fixed inference-time evaluation. Test results must
not be used to train, fine-tune, recalibrate, select a checkpoint, change gate
thresholds, choose more favourable UIDs, or redesign the conditions. If the
protocol needs a material change after test outputs have been inspected, retain
the original results and disclose the change as a post-test amendment.

## Local environment

Repository:

```text
/Users/yushanxie/workspace/cgvi/term3/dino-mechanics-memory
```

Dataset-generation and rendering repository:

```text
/Users/yushanxie/workspace/cgvi/term3/coderepos/DINO_VLM_sim_dataset_gen
```

Use the existing Conda environment:

```bash
conda activate mpm-dino-poc
cd /Users/yushanxie/workspace/cgvi/term3/dino-mechanics-memory
export PYTHONPATH="$PWD/src:$PWD/scripts"
```

The local environment has PyTorch with Apple MPS support. Use `mps` for model
inference when supported and fall back to CPU only when necessary. Record every
fallback. Do not request CUDA on this Mac. The existing DINO feature extractor
accepts CPU or CUDA, but not MPS, so run DINO extraction on CPU with float32
compute.

Blender executable:

```text
/Applications/Blender.app/Contents/MacOS/Blender
```

Trajectory renderer:

```text
/Users/yushanxie/workspace/cgvi/term3/coderepos/DINO_VLM_sim_dataset_gen/render_trajectory_video.py
```

Local dataset root:

```text
/Users/yushanxie/workspace/cgvi/term3/dino-mechanics-memory/new_datasets
```

## Authoritative implementation references

Read these files before implementing the tests:

```text
README.md
docs/MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md
docs/RIGID_MULTIBOUNDARY_DATASET_V2.md
scripts/export_material_routed_deformation_trajectory.py
scripts/batch_render_material_routed_v4.py
src/dino_mechanics_memory/material_routed_contact.py
src/dino_mechanics_memory/training.py
src/dino_mechanics_memory/memory.py
src/dino_mechanics_memory/trajectory_dataset.py
```

The selected inference path is:

1. frozen global physical trunk;
2. frozen DINO-only material gate;
3. frozen V3 linear contact correction for confident-rigid objects;
4. global pass-through for soft and uncertain objects;
5. headless interaction encoder;
6. deterministic routed-COM multi-bounce clock;
7. top-three retrieval from the frozen soft training bank;
8. Memory-first canonical deformation for soft and uncertain routes; and
9. deterministic final non-penetration projection for soft and uncertain
   outputs.

Do not introduce a learned event-time head, soft pose expert, angular corrector,
or ground-truth material input.

## Selected artifacts

Use exactly the following artifacts:

```text
config/deformation_stage1_v1.json

runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt
runs/official_rigid_multiboundary_v2/global/seed42/best.pt
runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt
runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt
runs/material_routed_contact_dino_gate_v3/material_gate/seed42/metrics.json
runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt
```

Use the frozen floor/box test manifest for queries:

```text
data/manifests/rigid_multiboundary_v2.json
```

Use the pure-soft training manifest to validate the retrieval-bank source UIDs:

```text
data/manifests/deformation_pure_cohorts_v1_candidate.json
```

The retrieval bank must remain training-only. A test UID must never be inserted
into the bank or used as a source memory.

## Implementation isolation

Do not modify the existing exporter, batch renderer, model implementation,
training scripts, checkpoints, manifests, or dataset payloads. Create a new,
isolated experiment package:

```text
experiments/generalisation_stress_test_v1/
  README.md
  common.py
  select_test_uids.py
  run_test_baseline_visuals.py
  run_test_appearance_intervention.py
  run_test_boundary_intervention.py
  run_test_autoregressive_rollout.py
  summarize_test_results.py
  tests/
    test_selection.py
    test_interventions.py
    test_autoregressive_windows.py
    test_metrics.py
```

New scripts may import and reuse model-loading functions from the existing
exporter. They must not patch or overwrite production files. Keep all outputs
under:

```text
runs/evaluation_generalisation_stress_test_v1/
```

## Deterministic random test selection

Select UIDs once, before rendering or inspecting predictions.

Use selection seed:

```text
20260828
```

Selection procedure:

1. Load `data/manifests/rigid_multiboundary_v2.json` without loading trajectory
   payloads.
2. Read only the test rows.
3. Define `soft` as the manifest `soft_inclusive` cohort and `rigid` as the
   `rigid_only` cohort.
4. Retain only rows containing both `floor` and `box` environments with at
   least four common retained rollout indices.
5. Sort eligible UIDs lexicographically.
6. Use Python `random.Random(20260828).sample(...)` to draw three soft and three
   rigid UIDs independently.
7. For each selected UID, take the first four sorted rollout indices that are
   retained in both floor and box environments.
8. Freeze the result before inference in:

```text
runs/evaluation_generalisation_stress_test_v1/selection.json
```

The selection record must contain:

- selection seed and algorithm;
- complete eligible UID lists;
- selected UIDs and cohorts;
- chosen rollout indices;
- manifest path and content hash;
- selection timestamp;
- `split: test`;
- `sealed_test_authorized: true`; and
- confirmation that no trajectory payload or prediction was inspected before
  selection.

Do not replace a selected UID because its result looks poor. If an asset needed
only for appearance rendering is unavailable, record that condition as
unavailable. A replacement may be drawn only for the appearance experiment,
using the same seeded ordering and a predeclared asset-availability criterion.
The original six-UID baseline, boundary, and autoregressive matrix must remain
unchanged.

## Shared inference harness

Implement a reusable harness in `common.py`. Adapt the logic in
`scripts/export_material_routed_deformation_trajectory.py` so that the selected
model and memory bank are loaded once per process.

The harness must expose and save:

- `p_soft` and route name;
- top-three retrieved training UIDs;
- routed COM and rotation;
- predicted canonical deformation;
- multi-bounce envelope and phase clock;
- point trajectory before final non-penetration projection;
- point trajectory after projection;
- per-frame projection displacement;
- active-point mask; and
- point-aligned DINO descriptors or their hash.

This separation is necessary because post-projection feasibility must not be
misreported as learned pre-projection boundary handling.

Every case must save compressed NPZ arrays and JSON provenance. Include all
checkpoint, bank, configuration, manifest and source-payload hashes.

## Baseline visual evidence

Before interventions, run ordinary selected-model inference for all 48 base
cases. Pass the exporter's explicit sealed-test acknowledgement or implement an
equivalent hard acknowledgement in the new script.

For every case, produce:

1. a renderer-ready predicted trajectory;
2. the matching ground-truth trajectory;
3. an overlay or side-by-side MP4 where supported;
4. a keyframe strip; and
5. a provenance and metric JSON file.

Use the same camera, bounds, point size, colours and frame selection for all
cases. Recommended keyframes are:

```text
0, 1, 5, 10, 20, 30, 45, 60
```

Each keyframe strip must label UID, family, environment, rollout, route and
frame. Do not manually choose favourable frames.

If a textured GLB is unavailable, render the exact point trajectory rather than
dropping the case. Textured-mesh motion is a visualisation of the predicted
points, not additional model output.

## Experiment A: appearance intervention

### Question

When mesh geometry, initial motion and boundaries remain fixed, how does a
controlled change in rendered material appearance affect the DINO-only route,
retrieved memories, deformation and final trajectory?

This is a counterfactual appearance-sensitivity test. Without a corresponding
physical resimulation, it does not establish that the altered trajectory is
physically correct.

### Conditions

For every eligible selected UID, use:

1. original appearance;
2. neutral matte grey;
3. metal-like PBR material;
4. wood-like PBR material;
5. fabric or leather-like PBR material; and
6. rubber-like PBR material.

Keep geometry, transforms, cameras, lighting, resolution, sampled points,
visibility masks and point-to-pixel coordinates unchanged. Vary only material
appearance. Do not use simple flat colour as the only distinction between
material conditions; control albedo, roughness and metallic response while
preserving geometry.

For computational economy, DINO features are generated once per UID and
appearance condition, then reused across that UID's eight environment/rollout
cases.

### DINO extraction

Use:

```text
/Users/yushanxie/workspace/cgvi/term3/coderepos/DINO_VLM_sim_dataset_gen/run_dino_features.py
```

Run DINOv2-small on CPU using float32 compute. Store each retexture in a new
temporary dataset-style directory. Never overwrite original renders or DINO
files.

Before extraction, verify exact equality of:

- sampled `points_physics`;
- `pixels_xy`;
- visibility flags;
- view names; and
- point-row ordering.

First regenerate DINO features from the original images. Compare them with the
stored descriptors. If this reproduction check fails materially, stop and
resolve camera, image-preprocessing or correspondence differences before using
the retextured results.

### Evidence and metrics

For each condition, render all four rollouts in floor and box settings. Report:

- `p_soft` and route transition;
- retrieved UIDs and top-three Jaccard overlap with the original;
- mean pointwise DINO cosine distance from the original;
- radius-normalised COM and point-trajectory change;
- SO(3) trajectory change;
- peak deformation divided by radius;
- deformation-envelope correlation; and
- projection magnitude.

Make one appearance comparison sheet per UID. Rows should be appearance
conditions and columns should contain rendered appearance, route/retrieval
summary and fixed trajectory keyframes.

## Experiment B: boundary intervention

### Question

Does PhysTrace respond coherently when the supplied planar boundaries are moved
at inference time?

### Conditions

Express shifts relative to the observed object radius `r`.

For floor cases:

```text
original
floor lowered by 0.25r
floor lowered by 0.50r
floor raised by 0.25r
floor raised by 0.50r when valid
```

Update both `floor_z` and the floor plane entry in `boundary_point`. Preserve
the plane normal.

For box cases:

```text
original
nearest prospective wall moved inward by 0.25r
nearest prospective wall moved outward by 0.25r
nearest prospective wall moved inward by 0.50r
nearest prospective wall moved outward by 0.50r
irrelevant non-contacted wall shifted by 0.50r
```

Define the prospective wall using only observed frames and the original
unmodified one-shot prediction, not ground-truth future frames. Record the
selection rule. Move plane points along their normals and preserve the inward
normal convention.

Reject a condition if a moved plane intersects a valid point in observed frame
0 or 1. Record the rejection; do not replace it with a milder, visually chosen
shift after inspecting the output.

### Evidence and metrics

For each intervention, render the original and modified boundary geometry with
the predicted points. Include a top or side view that makes plane displacement
clear. Report:

- predicted first-contact frame;
- minimum signed distance before projection;
- penetrating-frame rate and maximum depth before projection;
- projection magnitude and post-projection penetration;
- COM and point-trajectory change from the original boundary;
- predicted contact position relative to the moved plane; and
- tangential displacement during contact.

The material route should ordinarily remain identical because DINO is
unchanged. Flag any route change as an implementation error unless an input
other than the boundaries also changed.

Without matching resimulation, interpret this experiment as boundary
responsiveness and feasibility, not ground-truth trajectory accuracy.

## Experiment C: autoregressive rollout

### Question

How robust is the fixed-horizon model when generated point clouds are fed back
as new observations, although it was not trained autoregressively?

### Protocol

Use a five-future-frame chunk:

1. start with ground-truth frames 0 and 1;
2. predict the full future sequence;
3. retain the first five predicted future frames;
4. append them to the accumulated trajectory;
5. use the last two accumulated predicted frames as the next `x0` and `x1`;
6. repeat until 61 total frames are available; and
7. truncate the final chunk to the required length.

Preserve point identity, masks, point-aligned DINO, `dt`, gravity and boundary
inputs. Investigate the `reference`, neighbour graph and rest-edge contract
before implementation. Do not silently guess how they should be updated.

Implement two explicitly labelled variants if both are technically valid:

- fixed-reference autoregression, preserving the original reference, graph and
  rest-edge attributes; and
- re-anchored autoregression, consistently rebuilding reference-related
  geometry from the latest predicted observations.

Also implement a teacher-forced chunked control that restarts each five-frame
prediction from the corresponding two ground-truth frames. This separates
repeated-call behaviour from accumulated prediction error.

Compare:

1. ground truth;
2. standard one-shot PhysTrace;
3. teacher-forced five-frame chunks;
4. fixed-reference autoregression; and
5. re-anchored autoregression, if valid.

### Evidence and metrics

Render all methods using identical cameras and keyframes. Mark every five-frame
restart boundary in trajectory and error plots. Report by global frame:

- radius-normalised point error;
- COM error;
- SO(3) geodesic rotation error;
- deformation magnitude;
- minimum boundary distance;
- projection magnitude;
- inter-frame velocity; and
- discontinuity at chunk boundaries.

Summarise frames 2--10, 11--30 and 31--60 separately, plus final-frame error.
Record route and retrieved UIDs at every restart. Since DINO remains fixed, a
route change across chunks indicates an implementation error.

## Rendering requirements

The visual deliverable must make the full random test selection visible, not
only representative successes.

Produce:

- one index page showing the six selected UIDs and their cohorts;
- 48 baseline keyframe strips;
- 48 baseline ground-truth/prediction videos or point videos;
- per-UID appearance comparison sheets;
- per-case boundary comparison strips;
- per-case autoregressive comparison strips;
- a failure sheet containing every failed, rejected or visibly poor case; and
- contact/COM plots where motion differences are difficult to see in rendered
  frames.

Use deterministic filenames:

```text
<experiment>/<family>/<uid>/<environment>/rollout_<NN>/<condition>/...
```

Do not overwrite completed results unless an explicit `--overwrite` flag is
passed. Maintain a resumable case ledger.

## Quantitative reporting

Aggregate first by rollout within UID, then report across UIDs so that objects
with more successful rendered conditions do not dominate. Keep soft and rigid
families separate. Report floor and box separately before any combined mean.

The main summary must include:

- all six selected UIDs;
- all 48 base cases;
- successful, rejected and failed counts;
- per-UID values;
- family medians and ranges;
- environment-stratified values; and
- no claim of statistical population generalisation from only three UIDs per
  family.

## Verification

Before the full test run:

1. implement and pass unit tests using synthetic inputs;
2. perform a validation-split smoke test without changing the frozen protocol;
3. reproduce an existing baseline export;
4. compare CPU and MPS output for one validation case;
5. verify that the model and memory hashes match their checkpoint contracts;
6. verify that changing only boundaries leaves DINO, `p_soft` and route
   unchanged;
7. verify that changing only DINO leaves geometry and physical inputs unchanged;
8. verify all arrays contain finite values;
9. verify exactly 61 output frames after autoregressive truncation; and
10. verify the retrieval bank contains training UIDs only.

Once these checks pass, freeze the code commit and execute the already frozen
test selection. Do not debug by changing individual test cases. General code
failures may be corrected, but preserve the failed run ledger and record the
code revision used for every rerun.

## Required provenance

Every summary must record:

```text
experiment version
git commit and working-tree status
Conda environment
Python and PyTorch versions
device and CPU fallbacks
configuration hash
checkpoint hashes
gate-metrics hash
memory-bank hash
manifest hash
selection seed and selected UIDs
split: test
sealed_test_authorized: true
UID, cohort, environment and rollout
intervention parameters
metric definitions
render settings
success, rejection or failure status
```

## Agent deliverables

Return:

1. a concise implementation summary;
2. exact commands used;
3. all files created or modified;
4. the frozen `selection.json`;
5. validation smoke-test evidence;
6. CPU/MPS comparison;
7. completed-case and failure counts;
8. output locations for NPZ, JSON, PNG and MP4 artifacts;
9. compact result tables without thesis prose;
10. limitations of each experiment; and
11. confirmation that no existing model, exporter, training script,
    checkpoint, manifest, bank, dataset payload or thesis file was modified.

Do not interpret appearance-driven motion changes as recovered physical
parameters. Do not interpret deterministic post-projection feasibility as
learned contact accuracy. Do not present autoregressive results as the standard
PhysTrace inference mode.
