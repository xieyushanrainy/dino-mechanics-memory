# V5 Memory-first architecture

## Status

This document is the authoritative description of the retained V5 model. The
selected experiment is `shared-memory-first`, with validation scores
`0.86164645`, `0.96275637`, and `0.96731286` for seeds 42, 123, and 456
respectively (three-seed mean `0.93057189`). Lower is better.

## Inference graph

```text
observed frames + reference geometry + graph physics inputs
                         |
                         v
                shared physical trunk
                  /              \
 ballistic COM + residual      rotation
                  \              /
                   rigid reference trajectory
                              |
reference geometry -------- interaction encoder
physical point features ----/       |          \
                                  latent   contact logits*  event time
                                    |                         |
query DINO -- top-3 retrieval       |       source phase interpolation
                    |               |                         |
training-only source bank -> compact source encoder -> memory tokens
                                    \                         /
                         query-to-memory attention
                                    |
                 memory-conditioned reader with query-only subtraction
                                    |
                       zero-mean canonical deformation

* Contact logits are an auxiliary training output, not an inference condition.
```

## Stage 1: shared global physics

`V5SharedPhysicalModel` wraps a random-initialized V4.2-class pointwise graph and
temporal trunk. COM and rotation losses update the same trunk. COM retains the
analytic ballistic trajectory as its physical anchor and learns a residual.
Rotation is trained from random weights; identity remains the required fallback
used by the winning run.

No V4 weights initialize V5.

## Stage 2: causal interaction

`V5InteractionEncoder` consumes normalized reference points, the predicted rigid
reference trajectory, floor height, and shared physical point features. It
produces:

- a per-frame, per-point causal latent;
- per-point contact logits;
- one learned event-relative time per frame in `[-1, 1]`.

Ground-truth contact and event time are auxiliary training targets only. They are
not passed to the model at inference. The shared physical model is frozen in
this stage.

## Training-only memory bank and retrieval

The current bank contains exactly 20 permitted soft training UIDs and exactly
three entries per UID, corresponding to phases 2, 3, and 4. Each entry stores
reference coordinates, canonical deformation, contact, validity masks, and DINO
features. Validation and test trajectories cannot become sources.

The query's mean normalized DINO descriptor retrieves the top three source UIDs.
Training queries use leave-one-UID-out retrieval. DINO selects source objects but
is deliberately excluded from the mechanical source encoder.

For each retrieved source and phase, `CompactSourceEncoder` consumes normalized
source coordinates, normalized source deformation, and contact. Learned
cross-attention compresses the points into 32 tokens of width 128. Predicted
event-relative time linearly interpolates each source's three phase-token sets.

## Full deformation prediction

The query representation concatenates normalized reference coordinates with the
causal pointwise interaction latent. `MemoryFirstReader` projects the query and
cross-attends to all interpolated tokens from the three retrieved objects.

The reader predicts normalized XYZ deformation with a learned MLP, but subtracts
the response obtained with zero attended memory:

```text
normalized deformation = tanh(decoder(query, attended memory)
                            - decoder(query, zero memory))
```

It then scales by object radius, masks invalid points, and removes the pointwise
mean. Therefore the output is canonical zero-mean deformation, and zero memory
content produces exactly zero deformation.

There is no pre-memory deformation decoder, deformation base, amplitude head,
or residual added to a separately predicted deformation field. The compact
memory pathway is the complete deformation predictor.

## Stage 3 training and freezing

`shared-memory-first` loads matching-seed shared-global and interaction
checkpoints. The physical model is frozen and hash-protected. The interaction
encoder is initialized from Stage 2 and jointly fine-tuned with the source
encoder and memory reader.

The training objective is:

```text
event-normalized deformation MSE
+ 0.01 * contact auxiliary loss
+ 0.05 * event-time auxiliary loss
```

Validation and checkpoint selection use only event-normalized deformation MSE.
The winning experiment uses top-3 retrieval and identity rotation.

## Causal and provenance contract

At inference the query may use observed geometry, DINO, graph tensors, time
step, gravity, floor height, the causally predicted rigid trajectory, interaction
latent, and predicted event-relative time. The interaction encoder also computes
causal contact logits, but the deformation pathway does not consume those logits
directly: they are an auxiliary training output whose loss shapes the shared
interaction latent. Predicted event-relative time is consumed directly for
memory-phase interpolation.

The query must not use ground-truth contact, stage, event time, future
trajectory, deformation, target validity, or family/material labels.

Stored source geometry, deformation, contact, and phase annotations come only
from permitted training UIDs. Checkpoints record the bank content hash, retrieval
count, rotation policy, auxiliary weights, and `test_data_used: false`.
