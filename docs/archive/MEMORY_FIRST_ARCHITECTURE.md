# V5 Memory-first architecture

## Status and scope

This document describes the current selected architecture. It has two connected
conceptual parts:

1. the **winning rigid-motion path**, consisting of global COM and weighted-
   Kabsch rotation followed by separate linear and angular contact correction;
2. the **retained Memory-first deformation path**, consisting of causal
   interaction prediction, training-only memory retrieval, and a post-retrieval
   full-deformation reader.

The rigid-motion improvements have been implemented and evaluated. The
deformation training interface now executes the frozen, hash-verified global,
Gaussian-linear and angular checkpoints and supplies the resulting corrected
rigid trajectory to the interaction encoder. This interface is implemented but
has not yet been used for an official deformation run, so the repository must
not claim that the corrected rigid-plus-deformation pipeline has been trained
end to end.

The three principal rigid-motion improvements are:

1. **Integrated weighted Kabsch rotation with direct SO(3) geodesic
   supervision.** Kabsch is the rigid rotation construction, not merely a loss.
2. **Gaussian linear contact modelling.** A frozen-global recurrent corrector
   adjusts COM/velocity near contact and explicitly projects out penetration.
3. **A separate angular contact corrector.** A contact-gated SO(3) residual
   refines post-contact tipping and resting orientation while preserving rigid
   shape.

Failed joint, balanced-joint, prospective-contact, and floor-penalty variants
are historical evidence only in [`FAILED_EXPERIMENTS.md`](FAILED_EXPERIMENTS.md).

## Architecture overview

```text
observed frames + reference geometry + graph/physical inputs + boundaries
                                  |
                                  v
                  shared pointwise and temporal trunk
                         /                    \
        ballistic-plus-residual COM     pointwise motion evidence
                         |                    |
                         |          confidence-weighted Kabsch
                         |                    |
                         +---- global rigid proposal ----+
                                                       |
                                      Gaussian linear contact corrector
                                      (COM/velocity + non-penetration)
                                                       |
                                      Gaussian-gated angular corrector
                                      (post-contact SO(3) residual)
                                                       |
                                         selected rigid trajectory
                                                       |
                              frozen corrected-rigid interface
                                                       |
reference geometry + physical features ------ causal interaction encoder
                                                   |        |         |
                                                 latent  contact*  event time
                                                   |                  |
query DINO ---- top-3 training-only retrieval      |      phase interpolation
                    |                              |                  |
mixed rigid/soft bank -> compact source encoder -> mechanical memory tokens
                                      \            /
                                  query-to-memory attention
                                             |
                         post-retrieval full-deformation reader
                         with query-only subtraction
                                             |
                              zero-mean canonical deformation

* Contact logits are auxiliary training outputs, not inference conditions.
```

## Rigid stage 1: shared global COM and weighted-Kabsch rotation

`V5SharedPhysicalModel` starts from random weights. Its pointwise graph and
temporal physical trunk are shared by the COM and rotation objectives; no V4
checkpoint initializes it.

### COM

COM uses the analytic ballistic continuation from observed frames 0 and 1 as a
physical anchor and learns a residual correction. Boundary messages condition
both pointwise physical features and the COM residual.

### Rotation

The rotation path does not directly regress arbitrary future point clouds or
use identity rotation. It predicts, for every point and future frame:

- pointwise motion evidence relative to the normalized reference shape;
- a confidence weight describing how strongly that point should determine the
  rigid pose.

Differentiable weighted Kabsch finds the proper rotation matrix in SO(3) that
best aligns the reference points to this learned pointwise evidence. The output
is one rigid rotation per frame, so the reconstructed object remains rigid even
if the intermediate pointwise evidence is imperfect.

Training applies direct, pi-normalized SO(3) geodesic supervision to the Kabsch
rotation. The selected global objective balances radius-normalized COM with
rotation as:

```text
global loss = 1.0 * COM loss + 2.0 * geodesic rotation loss
```

Thus “Kabsch loss” is useful shorthand, but the precise design is **weighted-
Kabsch rotation representation plus geodesic rotation loss**.

## Rigid stage 2: Gaussian linear contact correction

After global training, the complete global model is frozen and hash-protected.
`GaussianContactRigidCorrector` trains only a small recurrent COM/velocity
correction module.

For each predicted frame, point-to-plane distances determine a Gaussian contact
strength. The response is strongest close to a boundary and decays smoothly
away from it. The recurrent state uses the proposal motion, preceding corrected
motion, physical context, boundary normal, and contact state to predict a
bounded linear correction.

After the learned update, deterministic plane projection translates the rigid
proposal out of any valid boundary. This makes non-penetration an explicit
geometric property rather than asking the network to learn it only from average
trajectory error. Weighted-Kabsch rotation remains frozen during this stage.

The corrector is trained and selected on rigid trajectories. It produced the
largest observed improvement in post-contact credibility, particularly for
penetration, false floating, and false rebound.

## Rigid stage 3: separate angular contact correction

The global and linear corrector checkpoints are then both frozen and hash-
protected. `GaussianAngularContactCorrector` trains a separate contact-gated
axis-angle residual.

The angular residual is composed with the frozen weighted-Kabsch rotation on
SO(3). Positions are reconstructed from corrected COM, corrected rotation, and
the unchanged reference shape. Consequently, the stage can refine post-contact
tipping and final resting posture without introducing deformation or breaking
rigidity. The preceding linear projection continues to provide non-penetration.

Linear and angular correction remain separate because this sequential design
performed better than the tested joint correctors. The selected rigid inference
path always executes global, linear, then angular correction in that order.

## Causal interaction stage

`V5InteractionEncoder` consumes:

- normalized reference geometry;
- a causally predicted rigid reference trajectory;
- shared physical point features;
- the available planar-boundary representation.

It produces:

- a per-frame, per-point causal interaction latent;
- per-point contact logits;
- one learned event-relative time per frame in `[-1, 1]`.

Ground-truth contact and event time are auxiliary training targets only. They
are never supplied as inference conditions. The physical model is frozen while
the standalone interaction checkpoint is trained.

`SelectedRigidPath` constructs this input in the selected order: global,
Gaussian-linear, then angular. Loading rejects mismatched seeds or corrector
checkpoints whose recorded upstream hashes do not match. Interaction and
Memory-first training freeze and protect the complete path. The correctors are
recurrent in prediction order and the wrapper accepts no target trajectory, so
the corrected interaction input preserves the causal inference contract.

## Training-only memory bank and DINO retrieval

For the selected `realistic_1k` cohort, the intended training-only bank scope is
120 permitted training UIDs: 80 soft-inclusive and 40 rigid. This mixed bank
allows the same family-agnostic reader to represent rigid and soft-solid
queries without adding a rigid/soft classification layer. Validation and sealed
test UIDs can never become memory sources.

Each UID has three phase slots for phases 2, 3, and 4. A phase slot stores:

- normalized reference coordinates;
- normalized canonical deformation;
- contact annotation;
- point-validity information.

An unavailable phase is represented explicitly as empty. Training retrieval is
leave-one-UID-out. Mean valid-point DINO is L2-normalized and used only to select
the top three source UIDs. DINO is deliberately not passed into the mechanical
source encoder and is not treated as a stiffness or material estimator.

For each retrieved source and phase, `CompactSourceEncoder` compresses the
mechanical fields into 32 learned tokens. Predicted event-relative time
interpolates the three phase-token sets before query-to-memory attention.

## Memory-first full-deformation reader

The query representation concatenates normalized query reference coordinates
with the causal pointwise interaction latent. `MemoryFirstReader` attends from
these query points to the interpolated source tokens and predicts the complete
canonical deformation.

There is no independent pre-memory deformation decoder, deformation base,
amplitude head, dynamic memory gate, or direct mechanics-copy branch. The
post-retrieval reader uses query-only subtraction:

```text
deformation_normalized =
    tanh(decoder(query, attended_memory)
       - decoder(query, zero_memory))
```

Zero memory content therefore produces exactly zero deformation. The result is
scaled by object radius, point-masked, and explicitly made zero-mean over valid
points.

During Memory-first training, the physical path is frozen and hash-protected.
The interaction encoder is initialized from its standalone checkpoint and then
jointly fine-tuned with the compact source encoder and memory reader. For the
new mixed cohort, the retained objective is:

```text
event-stabilized deformation MSE
+ 0.01 * contact auxiliary loss
+ 0.05 * event-time auxiliary loss
```

Validation and checkpoint selection use only the primary deformation metric.
The stabilization adds a small radius-relative energy floor so almost-rigid
targets cannot create unbounded normalized deformation losses.

## Causal inference and provenance contract

At inference, the query may use:

- frames 0 and 1 and reference geometry;
- graph, time-step, gravity, and boundary inputs;
- DINO features for source-object retrieval only;
- causally predicted global COM and weighted-Kabsch rotation;
- Gaussian linear and angular corrected rigid motion;
- shared physical features and causal interaction latent;
- predicted contact logits and predicted event-relative time;
- mechanical memory from permitted training UIDs.

It must not use:

- ground-truth query contact, stage, or event time;
- ground-truth future trajectory or deformation;
- family or material labels;
- validation or test examples as memory sources.

Stored source geometry, deformation, contact, and phase annotations may come
only from permitted training UIDs. Checkpoints record matching seed and stage,
protected upstream hashes, architecture contract, bank content hash where
applicable, and `test_data_used: false`.

## Current evidence

For the downloaded seed-42 rigid validation run:

| Metric | Global | Linear only | Linear + angular |
|---|---:|---:|---:|
| Post-contact point error | 0.6276 | 0.4682 | **0.4664** |
| Post-contact rotation | 42.02° | 42.02° | **41.17°** |
| Late rotation | 45.71° | 45.71° | **44.95°** |
| Penetrating-frame rate | 49.3% | **0%** | **0%** |
| False-floating rate | 31.7% | **7.15%** | approximately preserved |
| False-rebound rate | 31.2% | **6.75%** | approximately preserved |

The linear corrector supplies the dominant contact-credibility improvement; the
angular corrector gives a smaller numerical but visible resting-orientation
improvement.

The historical, pre-corrector Memory-first deformation validation scores were
`0.861646`, `0.962756`, and `0.967313` for seeds 42, 123, and 456 respectively
(mean `0.930572`). They establish non-zero deformation capacity but are not
results for the new corrected rigid-to-deformation pipeline.
