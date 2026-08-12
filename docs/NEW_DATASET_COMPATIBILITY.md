# New dataset compatibility and external-force v1 cohort

## Scope

This audit covers `new_datasets/realistic_1k` and
`new_datasets/kubric_data` against the retained V5 Memory-first contract. It
does not change the architecture, loader, training stages, or legacy split.
Legacy trajectory files, including the sealed test trajectories, were not
opened.

The frozen selection is `data/manifests/external_force_v1.json`. It references
the source payloads in place and does not duplicate them.

## Compatibility summary

| Contract property | Current V5 | realistic_1k | kubric_data |
|---|---:|---:|---:|
| Persistent points | yes | yes | yes |
| Points per sample | 2,048 | 2,048 | 2,048 per scene |
| Frames | 61 | 61 | 24 |
| Observed/predicted split | 2/59 | can use 2/59 | incompatible without temporal adaptation |
| DINO width | dataset-dependent input | 384 | 384 |
| Graph | single-object reference graph | must be built; structural groups are available | supplied, but scene-level and disconnected by object |
| Gravity | explicit input | fixed `[0,0,-9.81]` | not exposed as a sample tensor |
| Floor | scalar `floor_z` | scalar floor at zero | no equivalent recorded boundary input |
| External action | no explicit input | eight recorded impulses per UID | no matching explicit intervention |
| Object scope | one object | one possibly multi-region asset | 2–10 rigid objects per scene |
| Canonical deformation | full point field | meaningful for soft-inclusive samples | exactly rigid per object |

## realistic_1k

All 525 UIDs have 2,048 points, 61 frames, eight impulse rollouts, 384-wide
DINO, gravity, and a floor at `z=0`. This is the closest source to the current
trajectory contract.

The impulse is applied for one numerical step. Consequently, frames 0 and 1
can causally expose its initial effect, but V5 has no explicit force vector,
application point, or duration input. The current model could learn continuation
from the observed response, but it cannot represent a counterfactual requested
impulse before that impulse is visible. Explicit force-conditioned capability
therefore remains outside the present architecture contract.

The package does not contain additional walls or obstacles. Its recorded
environmental boundary is the floor. Mixed solver regions and changing
`point_active` masks are additional mechanical/validity conditions, not explicit
environmental boundary geometry.

Rigid and soft-solid regions can be treated as one unlabeled point system. The
material IDs and family labels must remain sampling/audit metadata and must not
be inference inputs. The available structural-group and region IDs are useful
for constructing graph connectivity without declaring material family; a plain
global k-nearest-neighbour graph may incorrectly connect separate components.

## kubric_data

The 1,000 HDF5 scenes are internally consistent: every scene has 24 frames,
2,048 persistent points, 384-wide DINO, an object-separated surface graph, and
2–10 rigid objects. Isolated-view DINO coverage is high; the median is 1,984
valid points. The data are useful evidence for rigid motion and multi-object
interaction.

They are not directly compatible with current V5 training. The trajectory
horizon is 24 rather than 61 frames, the 2,048-point budget is shared by several
objects, and gravity/floor/impulse inputs do not match the current sample
contract. Splitting scenes into objects and temporally resampling would define a
new adapter contract and could erase collision context. Kubric is therefore
deferred from v1 rather than silently converted.

## v1 selection

The cohort uses only `realistic_1k` and applies these rules:

- accept only `rigid` and `soft_solid` physical types;
- exclude cloth, liquid, and granular samples because the retained canonical
  deformation and phase assumptions have not been validated for them;
- require a verified solver contract, zero VLM repairs, and at least 512 valid
  DINO points (25%);
- exclude every UID present in any legacy train, validation, or sealed test
  split, preventing identity leakage across datasets;
- use UID-disjoint deterministic splits;
- retain all eight impulse rollouts for every selected UID;
- use family/type metadata for selection and reporting only.

The resulting cohort is:

| Split | Soft-inclusive UIDs | Rigid-only UIDs | Total UIDs | Trajectories |
|---|---:|---:|---:|---:|
| Train | 80 | 40 | 120 | 960 |
| Validation | 10 | 5 | 15 | 120 |
| Test | 8 | 4 | 12 | 96 |

All 98 quality-cleared soft-inclusive UIDs are retained. Rigid-only UIDs are
deterministically subsampled to 49, giving a 2:1 soft-to-rigid ratio. This makes
rigid memory available without allowing its near-zero canonical deformation to
dominate the source pool. It reduces but does not mathematically prevent a soft
query from retrieving rigid sources, because current retrieval is based only on
DINO similarity.

The 120 training UIDs are the candidate memory-source scope. This is not a
serialized V5 bank: the current bank builder is fixed to 20 legacy soft UIDs and
derives phases from floor impact. Impulse-relative phase semantics must be
reviewed before constructing a mechanical bank from these trajectories.

## Reproduction

Run from the project root:

```bash
python scripts/assemble_extended_dataset.py \
  --realistic-root new_datasets/realistic_1k \
  --kubric-root new_datasets/kubric_data \
  --legacy-manifest data/manifests/uid_splits.json \
  --output data/manifests/external_force_v1.json
```

Canonical manifest content SHA-256:

```text
9e07be4ef4b737ef8d718157c72c6bcf44fabca7c31e9483f431f4b3ba4a4b97
```

Physical manifest file SHA-256:

```text
617ead98a63f69f50a5690a483ad5d580413a6fe126dcb36fad9c8000d02dd41
```

## Minimal training adaptation

`RealisticImpulseDataset` treats each of the eight rollouts as an independent
episode. Frames 0 and 1 remain observed and frames 2–60 remain the 59 targets.
The adapter supplies the unchanged V5 inputs and builds the reference graph
from rollout frame 0. Force metadata and family/material labels are not model
inputs.

All three stages train on rigid and soft-inclusive query episodes. Each external
epoch uses one randomly selected rollout from every training UID, preserving the
selected 80:40 (2:1) soft-inclusive-to-rigid ratio exactly. The training-only
bank also contains all 120 UIDs.

Stage 3 uses a single family-agnostic stabilized deformation objective. It adds
an energy floor of `(0.01 * object_radius)^2` to target deformation energy.
This retains event normalization for deformable targets while preventing the
near-zero energy of rigid targets from producing unbounded gradients. Family
labels are not passed into the model or used to branch the loss.

Unlike the retained legacy winning run, the external-force launcher uses the
learned rotation predicted by the matching-seed Stage-1 checkpoint throughout
Stages 2 and 3. It does not enable the identity-rotation fallback.

External Stage 1 is capped at 120 epochs and starts AdamW at `2e-4`. Validation
plateaus reduce the learning rate by a factor of `0.5` after 5 non-improving
epochs, down to `1e-6`. Checkpoint early stopping remains at 20 non-improving
epochs. Its direct rotation target is the Kabsch orientation supervised by
SO(3) geodesic angle divided by pi. The radius-normalized COM loss group has
weight `1.0` and the rotation loss group has weight `2.0`; valid soft-inclusive
and rigid orientations receive equal direct rotation weight. Stages 2 and 3
retain their fixed learning rate.

The bank still stores three floor-impact phases. When a phase is absent it is
represented as an empty mechanical entry. Retrieval DINO remains object-level
and valid even when phase 2 is absent. This permits training to run without
claiming that every impulse rollout contains every impact phase.

### Lab execution

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
csh -f scripts/create_lab_venv.csh

.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"

mkdir -p runs/external_force_geodesic_v1
nohup csh -f scripts/train_external_force.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/external_force_geodesic_v1/console.log &
echo $! >! runs/external_force_geodesic_v1/launcher.pid
```

Monitor with:

```csh
tail -f runs/external_force_geodesic_v1/console.log
```

The launcher runs seeds 42 and 123 sequentially, completing all three stages
for seed 42 before starting seed 123. It writes matching-seed global,
interaction, and deformation checkpoints under
`runs/external_force_geodesic_v1/`, plus the shared mixed mechanics bank under
`runs/external_force_geodesic_v1/bank/`. Every epoch reports its duration and
cumulative stage time; each completed seed reports end-to-end and total
pipeline minutes. These measurements, rather than an assumed GPU throughput,
determine whether a particular RTX 4060 installation can finish within the
11-hour window.

### Fast weighted-Kabsch rotation MVP

The optional fast rotation experiment protects each matching-seed global
checkpoint and trains only a shallow pointwise adapter. The adapter predicts
per-point motion evidence and confidence; differentiable weighted Kabsch
produces the proper rotation matrix. Its objective is pi-normalized SO(3)
geodesic error plus a `0.25` key-horizon term. COM and the physical trunk are
hash-protected and cannot change. This experiment does not replace the global
checkpoint or automatically alter Stages 2 and 3.

```csh
mkdir -p runs/rotation_kabsch_fast_v1
nohup csh -f scripts/train_rotation_kabsch_fast.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/rotation_kabsch_fast_v1/console.log &
echo $! >! runs/rotation_kabsch_fast_v1/launcher.pid
```

It runs seeds 42 and 123 for at most 30 epochs each, with early stopping after
8 non-improving epochs. Use the printed epoch durations to verify the local
two-hour budget.

### Floor-aware seed-42 fine-tuning MVP

After the weighted-Kabsch seed-42 run, the optional floor-aware stage freezes
the physical feature trunk and updates only the COM residual head and Kabsch
adapter. It retains the original COM and geodesic rotation supervision, then
adds radius-normalized rigid-envelope clearance matching, an asymmetric floor
penetration penalty, and contact-phase clearance-velocity matching. This is a
separate experiment and does not overwrite the global or Kabsch checkpoints.

```csh
mkdir -p runs/floor_aware_kabsch_v1
nohup csh -f scripts/finetune_floor_kabsch.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/floor_aware_kabsch_v1/console.log &
echo $! >! runs/floor_aware_kabsch_v1/launcher.pid
```

The launcher expects the matching inputs at
`runs/external_force_geodesic_v1/global/seed42/best.pt` and
`runs/rotation_kabsch_fast_v1/seed42/best.pt`. It trains for at most 20 epochs
at learning rate `5e-5`, with early stopping after 6 non-improving epochs, and
writes `runs/floor_aware_kabsch_v1/seed42/best.pt`.
