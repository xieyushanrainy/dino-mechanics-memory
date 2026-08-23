# Stage-1 deformation working checkpoint

## Status and scope

This document records the current **working deformation reference**:

```text
runs/deformation_direction_curriculum_v1/stage1_direction/seed42/best.pt
```

It is the preferred checkpoint when the immediate goal is to obtain visible,
non-collapsed soft-body deformation while retaining the best balance currently
observed between vector error, deformation amplitude, and direction. It is a
research checkpoint, not a deployment-ready end-to-end model: its rigid/soft
decision is still an oracle cohort label.

This checkpoint belongs to the historical deformation experiment stack whose
upstream rigid path is frozen `global -> linear -> angular`. That must not be
confused with the repository's newer authoritative pre-deformation architecture
in `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V2.md`, which has a different
material-routing and rigid-path contract.

## Checkpoint identity and integrity

| Field | Value |
|---|---|
| Experiment | `deformation_direction_curriculum_v1` |
| Stage | Stage 1, direction acquisition |
| Seed | 42 |
| Best epoch | 20 |
| Architecture contract | `v5_oracle_gated_soft_only_memory_first_stage_v1` |
| Deformation initialization | Fresh decoder; no older deformation base |
| Rigid path | Frozen official corrected global, linear-contact, angular-contact stack |
| Protected rigid-path SHA-256 | `44a0ec8faf2f6803acebbf3cb43301deec7d9be3be2a2ef169ddba33885eb303` |
| Bank SHA-256 | `b2b36f20948d60a5149bf95d92859a5b3727b5b94a4ad6c9e0a7b842c290466e` |
| Sealed test used | No |

The checkpoint contains the full staged model state, including the frozen rigid
path and trainable deformation components. It has 2,203,046 stored parameters
and approximately 8.4 MiB of float32 tensor data; this is not the size of the
deformation head alone.

## Architecture

```text
query object
    |
    +-- frozen corrected rigid path --------------------> rigid trajectory
    |       global -> linear contact -> angular contact
    |
    +-- interaction encoder(reference geometry,
    |      rigid trajectory, physical features, boundary)
    |           |                         |
    |           |                         +--> contact/event-time auxiliaries
    |           +--> 128-D pointwise query latent
    |
    +-- mean valid DINO descriptor --> top-3 soft-bank UIDs
                                         |
                                         +--> 3 event phases per UID
                                              normalized xyz + deformation
                                              + contact + validity
                                                        |
                                              compact source encoder
                                              32 x 128 tokens/phase
                                                        |
event time ----------------------------------> phase interpolation
                                                        |
query = [normalized xyz, interaction latent]            |
                    |                                   |
                    +---------- attention reader <-------+
                                    |
                          memory-conditioned deformation
                                    |
        subtract query-only response, tanh bound, radius scale,
                   validity mask, and zero-centre points
                                    |
                         canonical deformation field

oracle rigid query ----------------------------------> exact zero deformation
```

### Frozen rigid prediction

The deformation experiment starts from the corrected rigid checkpoints:

- `runs/official_rigid_multiboundary_v2/global/seed42/best.pt`
- `runs/official_rigid_multiboundary_v2/linear_contact/seed42/best.pt`
- `runs/official_rigid_multiboundary_v2/angular_contact/seed42/best.pt`

The selected rigid path is frozen and hash-protected. It supplies the predicted
rigid trajectory and physical features used by the interaction encoder; the
deformation branch predicts a canonical non-rigid residual rather than relearning
the whole motion.

### Interaction encoder

`V5InteractionEncoder` receives radius-normalized reference geometry, the
predicted rigid trajectory, physical features, and the boundary representation.
It produces a 128-dimensional latent for every query point and frame, plus
contact logits and a normalized event time. The latter two are training
auxiliaries. The interaction encoder was initialized from:

```text
runs/deformation_single0_multimean_v1/interaction/seed42/best.pt
```

It is jointly fine-tuned with the memory reader in this deformation stage.

### DINO retrieval and the Single-0 bank

DINO is used as a **retrieval key**, not as a direct decoder input. A query UID
is represented by the L2-normalized mean of its valid pointwise DINO features.
The three nearest bank UIDs are selected; training retrieval excludes the query
UID itself. The source encoder and deformation decoder do not receive raw DINO.

The retained bank design is pure-soft **Single-0**:

- 61 training soft-object UIDs;
- rollout zero only;
- phases 2, 3, and 4 per UID;
- top-3 retrieval;
- no rigid objects in the deformation bank.

For each retrieved phase, the compact source encoder consumes seven channels:
normalized coordinates (3), canonical deformation (3), and contact (1), with a
separate validity mask. It emits 32 tokens of width 128. Predicted event time
interpolates the three phase token sets before cross-attention with the query.

### Memory-first deformation decoder

The memory reader attends from a 131-dimensional query (3 normalized coordinate
channels plus the 128-dimensional interaction latent) to the interpolated source
tokens. The decoder predicts the complete deformation; there is deliberately:

- no deformation base copied from an older design;
- no direct mechanics-field copy;
- no amplitude head;
- no FiLM/counterfactual reader in this checkpoint;
- no learned rigidity gate integrated into this checkpoint.

The query-only decoder response is subtracted from the memory-conditioned
response. The result is `tanh` bounded in normalized space, scaled by object
radius, masked, and zero-centred across valid points. A zero-memory input is
therefore constrained to give exact-zero deformation.

### Oracle rigid/soft branch

Pure rigid examples bypass interaction, retrieval, source encoding, and the
deformation reader and receive exactly zero deformation. This removes the
observed conflict between learning nonzero soft deformation and suppressing
false deformation on rigid objects. It is a controlled experiment: deployment
does not have the oracle label. The separately trained rigidity gate in
`runs/rigidity_gate_v1` has not been integrated or validated as a replacement.

## Dataset contract and rebalancing

The approved candidate manifest is:

```text
data/manifests/deformation_pure_cohorts_v1_candidate.json
```

Manifest SHA-256:
`30845f361fecd12fbebd43f698b76195ccfedbb2ed1d48baf7b16019f5e00f54`.

| Split | Pure soft UIDs | Pure rigid UIDs | Total UIDs | Rollouts |
|---|---:|---:|---:|---:|
| Train | 61 | 61 | 122 | 976 |
| Validation | 13 | 13 | 26 | 208 |
| Sealed test | 12 | 12 | 24 | 190 |

The rebalancing work made the deformation experiment identifiable and prevented
dataset composition from dominating the result:

1. Only floor-only episodes are used, removing boundary-type variation from
   this deformation study.
2. Pure soft objects must have exactly the `[soft_solid]` structural cohort.
   Hybrid or mixed-material soft-inclusive objects are excluded.
3. Rigid controls must have exactly one structural group. Nine provisional
   multigroup controls were removed.
4. The soft and rigid cohorts are equal in UID count in every split.
5. Splits are UID-disjoint, require at least six clean rollouts, and require a
   clean rollout zero.
6. Training samples UIDs uniformly and draws rigid/soft equally. This prevents
   objects with more rollouts, or an easier cohort, from dominating the gradient.
7. The sealed test split has not been loaded for model selection.

The dataset audit found a median pure-soft displacement amplitude of about
5.55% of object radius, with a maximum near 41.10%; rigid displacement was
numerically near zero. Within the soft cohort, DINO distance had only a weak
relationship with deformation amplitude. DINO should therefore be interpreted
as a semantic/appearance retrieval key, not a stiffness or amplitude estimator.

## Stage-1 objective

For a soft sample, the optimized loss is conceptually:

```text
L = 2 L_vector
  + 2 (0.5 L_amplitude + 0.5 L_direction)
  + 0.01 L_contact
  + 0.05 L_event_time
```

The factors of two preserve the pure-soft objective scale because validation
and sampling contain equally sized rigid and soft cohorts while rigid examples
bypass regression. Reported soft vector metrics are unscaled.

- `L_vector` is the original event-stabilized, radius-normalized pointwise
  deformation loss, with radius floor 0.01.
- `L_amplitude` is an event-phase amplitude Smooth-L1 term. It directly
  penalizes predicting too little total deformation.
- `L_direction = 1 - cosine` aligns the predicted and target global deformation
  vectors and, importantly, supplies a useful gradient near a zero prediction.
- Contact and event-time losses supervise the interaction representation.

The amplitude and direction weights are both 0.5 for all Stage-1 epochs. There
is no amplitude-floor hinge in Stage 1.

## Training and checkpoint selection

| Option | Value |
|---|---:|
| Epoch budget | 24 |
| Draws per epoch | 320 |
| Learning rate | `3e-4` |
| Weight decay | `1e-4` |
| Gradient accumulation | 4 |
| Early-stopping patience | 12 |
| LR plateau patience/factor | 3 / 0.5 |
| Minimum LR | `1e-6` |

The intended feasibility gate required both:

```text
soft amplitude fraction >= 0.40
soft direction cosine   >= 0.35
```

Among feasible epochs, minimum soft vector loss would win. If no epoch was
feasible, selection minimized normalized constraint shortfall before composite
loss. No epoch met both thresholds, so the selected epoch is the best
constraint-aware compromise—not a passing or fully promoted checkpoint.

## Current validation result

| Metric | Stage-1 result |
|---|---:|
| Soft vector loss | 0.871110 |
| Soft amplitude loss | 0.568566 |
| Soft direction loss | 0.765878 |
| Soft amplitude fraction | 0.382539 |
| Soft direction cosine | 0.234122 |
| Rigid deformation loss | `5.31e-10` |
| Constraint feasible | No |

Per-UID soft validation monitoring covers 13 UIDs:

| Statistic | Vector loss |
|---|---:|
| Mean | 0.871110 |
| Median | 0.863588 |
| 90th percentile | 0.941603 |
| Worst | 0.982786 |

Worst UID: `af71d7fe4b87409f8d9b81452fcb9847`.

Relative to the preceding oracle anti-collapse checkpoint, Stage 1 improved
soft vector loss from 0.877173 to 0.871110 (about 0.69%), retained nearly the
same amplitude fraction (0.384920 to 0.382539), and improved direction cosine
from 0.227332 to 0.234122 (about 3.0% relative). This is why it is retained as
the current balanced deformation reference.

The subsequent Stage-2 refinement reduced vector loss further to 0.862391 but
regressed amplitude fraction to 0.332300 and cosine to 0.221501. Stage 2 is not
the working checkpoint because it moved back toward the visually undesirable
low-amplitude solution.

## Improvements and evidence leading to Stage 1

| Change or experiment | Finding | Status in Stage 1 |
|---|---|---|
| Pure, balanced, UID-disjoint floor-only cohorts | Removed mixed-soft ambiguity, multigroup rigid controls, and rollout-count bias | Retained |
| Single-0 versus multi-mean bank | Multi-mean did not justify its extra bank construction, storage, and compute | Single-0 retained |
| Cohort-weighted rigid loss | Reduced false rigid deformation, but a shared soft/rigid objective still learned a compromise | Superseded by oracle bypass |
| Oracle rigid gate | Soft validation loss stayed viable while rigid output became exact zero; isolated the loss conflict | Retained as research control |
| Single-object and four-object compute-matched overfits | Mean memorization loss 0.0849, worst 0.1776: decoder capacity exists; full-data collapse is primarily multi-object interference/conditioning | Diagnostic evidence |
| UID-uniform plus hard-quartile sampling | Improved aggregate vector loss, but amplitude fraction remained 0.131 and five validation UIDs were near zero | UID monitoring retained; hard weighting not retained |
| Per-UID, median, p90, and worst-object monitoring | Prevented aggregate mean loss from hiding object-specific collapse | Retained |
| Amplitude auxiliary at 0.5 | Raised validation amplitude from the collapsed regime to about 0.385 | Retained |
| Direction auxiliary | Addresses averaging and supplies gradient at/near zero prediction | Increased from 0.1 to 0.5 |
| Constraint-aware checkpoint selection | Makes amplitude and direction explicit selection requirements instead of relying on a composite alone | Retained, although thresholds remain unmet |
| Two-stage vector refinement | Lower vector loss but lost amplitude and direction | Rejected; remain on Stage 1 |
| Learned rigidity gate | Promising separate classifier experiment, but likely confounded by cohort/source cues and not integrated | Future work, not part of checkpoint |

The key lesson is that lower vector loss alone is not sufficient: a model can
obtain a respectable average pointwise loss by predicting very little motion.
Balanced data and per-UID monitoring expose the failure, the oracle removes the
rigid/soft gradient conflict, and amplitude plus direction supervision makes
visible deformation an explicit optimization target.

## Bank size and deployment implications

The compact representation is 3 phases x 32 tokens x 128 float32 values per
object, or 49,152 bytes (48 KiB) per object. For 61 bank UIDs, mechanics tokens
occupy 2,998,272 bytes. A 61 x 384 float32 descriptor table adds 46,848 bytes,
for approximately 3.05 MB total before container overhead.

The architecture can export these encoded tokens and discard raw source
pointwise DINO and source-encoder inputs. The exported artifact currently in the
direction-curriculum run was produced from Stage 2, however; a dedicated Stage-1
token export should be generated before claiming a Stage-1 deployed package.
The query still needs DINO feature extraction (or an equivalent descriptor) to
select its nearest bank UIDs. Thus the correct deployment claim is that **bank
side** raw pointwise DINO and original point-resolution source data need not be
retained—not that DINO disappears from query inference.

## Known limitations and next steps

1. **Oracle routing is the main blocker.** A learned, independently validated
   rigidity gate must replace the ground-truth cohort label without allowing
   rigid objects to deform or soft objects to be routed to exact zero.
2. **Selection requirements were not met.** Amplitude 0.3825 is below 0.40 and
   cosine 0.2341 is well below 0.35. The checkpoint is working, not promoted.
3. **Retrieval use is not yet demonstrated for Stage 1.** Adjacent experiments
   showed weak changes under counterfactual source retrieval. Stage 1 needs its
   own top-3 versus counterfactual retrieval panel before claiming that retrieved
   mechanics materially control the output.
4. **Validation is small and test remains sealed.** All comparisons above use
   13 soft validation UIDs; no test result should be inferred.
5. **The rigid upstream stack is experiment-specific.** Porting this deformation
   branch onto the current material-routed architecture requires an explicit
   integration experiment rather than silently mixing checkpoint contracts.

## Reproduction inputs

The clean, Stage-1-only resumable launcher is:

```text
scripts/train_deformation_stage1.csh
```

Its Stage-1 inputs are:

```text
config/deformation_stage1_v1.json
data/manifests/deformation_pure_cohorts_v1_candidate.json
runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt
runs/deformation_single0_multimean_v1/interaction/seed42/best.pt
runs/official_rigid_multiboundary_v2/global/seed42/best.pt
runs/official_rigid_multiboundary_v2/linear_contact/seed42/best.pt
runs/official_rigid_multiboundary_v2/angular_contact/seed42/best.pt
```

`latest.pt` supports epoch-boundary resume. Reproduction must preserve the
manifest, bank, rigid-path hashes, seed, and oracle-gate setting above.

The original two-stage launcher remains under `archive/experimental_code/` only
as experiment provenance. It is not part of the supported code path.
