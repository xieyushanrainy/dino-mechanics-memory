# Material-routed deformation development record

> Historical note: this document records the earlier directional-v2 selection
> and its experimental lineage. It is not the current architecture. The
> standalone authoritative design is
> `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md`.

## 1. Status and scope

### Selected result: directional MVP v2

The selected successful deformation realization is
`material_routed_deformation_directional_mvp_v2`, seed 42, best epoch 60:

```text
runs/material_routed_deformation_directional_mvp_v2/seed42/best.pt
```

Its checkpoint contract is:

```text
v5_material_routed_causal_directional_memory_first_v2
```

This selection supersedes the ground-truth-vector v1 objective and the two
intermediate causal MVP objectives for the current visual-deformation path. It
does not change the authoritative frozen global trunk, material gate, rigid
expert, routing thresholds, soft global-pass-through policy, or memory bank.
The interaction and deformation modules were initialized freshly; no earlier
deformation checkpoint was fine-tuned.

Validation evidence at the selected checkpoint is:

| Metric | Value |
|---|---:|
| composite validation loss | `0.00996843` |
| causal envelope loss | `0.00649943` |
| envelope correlation | `0.987314` |
| peak deformation / radius | `0.0499896` |
| compression-direction loss | `0.00108712` |
| restoration-direction loss | `0.00158279` |
| temporal smoothness | `0.00391898` |
| contact-band energy fraction | `0.279971` |
| pre-contact deformation / radius | `0.00092543` |
| terminal and strain-cap losses | `0.0` |

All validation examples used the soft route. The sealed test was not used for
training, debugging, checkpoint selection, or the success decision recorded
here. The run stopped at epoch 80 after 20 non-improving epochs, retaining
epoch 60. The remaining measured weaknesses are early/broad peak saturation
and inconsistent contact localization on the hardest UIDs; these are follow-up
quality improvements rather than evidence of magnitude or direction collapse.

`material_routed_deformation_v1` predicts the future motion of a sampled 3D
object after an impulse and contact with planar boundaries. The input contains
two observed point-cloud frames. The output is a 59-frame point trajectory,
decomposed into centre-of-mass (COM) translation, rigid rotation, and canonical
non-rigid deformation.

The complete architecture is:

```text
frozen global physical trunk
          |
          +---- frozen DINO-feature material gate
          |                 |
          |        p_soft and route ID
          |                 |
          +---- confident rigid ----> frozen V3 linear contact correction
          |
          +---- soft/uncertain -----> frozen-global pose pass-through
                                            |
                                  fresh interaction encoder
                                            |
                                  memory-first deformation
```

The global motion model, rigid contact expert, material gate, and routing
thresholds are frozen. Only the interaction encoder and memory-first
deformation module are trained in this stage. The training cohort contains
soft objects only.

**DINO features** are pointwise visual descriptors extracted from the observed
object. They provide an object-level material-routing signal and a similarity
key for retrieving examples from the mechanical memory bank. They are not used
as a direct deformation-amplitude input.

Each physical object has a stable unique identifier (**UID**). Dataset splits
are UID-disjoint, so trajectories from one object cannot appear in both
training and validation. A **rollout** is one simulated impulse trajectory for
a UID under a specified environment and force configuration.

The selected training contract is:

```text
v5_material_routed_causal_directional_memory_first_v2
```

The training command is exposed as:

```text
python -m dino_mechanics_memory.cli train material-routed-deformation-directional-mvp-v2 ...
```

The supported launcher is:

```text
archive/experimental_code/scripts/train_material_routed_deformation_directional_mvp_v2.csh
```

This document describes the code as implemented. Training and resumable
checkpointing are implemented. A packaged end-to-end inference wrapper that
adds the predicted canonical deformation only on non-rigid routes is not yet
implemented; Section 8 defines that required composition precisely.

### 1.1 Component summary

| Component | Purpose | Status in this stage |
|---|---|---|
| Global physical trunk | Predict causal COM, rotation, and physical features | Frozen |
| Material gate | Estimate whether the object is soft | Frozen |
| Linear contact expert | Correct confident-rigid contact motion | Frozen |
| Interaction encoder | Encode routed pose–boundary interaction | Trainable |
| Mechanical memory | Store soft deformation examples | Frozen data |
| Source encoder | Compress retrieved examples into mechanics tokens | Trainable |
| Deformation reader | Predict deformation from interaction and memory | Trainable |

## 2. Design objective

The model separates two physical problems:

1. **Rigid causal motion:** predict an object's COM and rotation while enforcing
   contact behavior for confidently rigid objects.
2. **Canonical non-rigid deformation:** for soft or uncertain objects, predict a
   zero-centred deformation field relative to the routed global pose.

Material routing occurs before interaction and deformation. The deformation
model therefore does not need to learn that rigid objects should produce zero
deformation. Confident-rigid objects bypass it by construction. At inference,
the route is determined entirely from observed DINO features; no ground-truth
material label is required.

Version 1 deliberately does not give material
probability or route ID to the interaction/deformation networks. Routing changes
the causal pose, but the classifier score cannot directly scale deformation.

## 3. Inputs, coordinate systems, and output

### 3.1 Causal inputs

The frozen global model consumes two observed point-cloud frames and static or
observed scene information, including:

- `x0`, `x1`: the two observed object point sets;
- `input_mask`: valid object points;
- observed pointwise DINO features and their validity mask;
- graph connectivity and rest-edge information;
- time step, gravity, and force-related model inputs;
- one or more planar boundaries represented by point, normal, velocity, and
  validity mask; a floor-only representation is converted to the same boundary
  interface.

There are 59 predicted frames. No target-time trajectory, future contact label,
material label, or deformation target is an inference input.

### 3.2 Canonical geometry

Let the masked centre of the last observed point set be `c1`. The canonical
reference shape and radius are:

```text
q_n = x1_n - c1
r   = max_n ||q_n|| over valid points
```

The deformation module predicts a canonical field `d_tn`. World-space points
are reconstructed as:

```text
x_tn = c_t + (q_n + d_tn) R_t
```

where `c_t` and `R_t` are the routed COM and rotation. The implementation uses
row-vector rotation through `einsum("btni,btij->btnj", ...)`.

The deformation field is zero-centred across valid points at every frame, so it
cannot change COM. Translation remains the responsibility of the routed pose.

## 4. Frozen material-routed rigid path

### 4.1 Shared global physical trunk

Class: `V5SharedPhysicalModel`

Contract:

```text
v5_generic_boundary_kabsch_physical_v1
```

The global model contains:

1. a `V42RotationAwareSurrogate` physical core with width 128, four blocks,
   four attention heads, dropout 0.1, and a 59-frame horizon;
2. a generic planar-boundary graph using the three closest active boundaries;
3. a boundary-to-point projection that augments pointwise physical features;
4. a boundary-conditioned COM residual head;
5. a pointwise weighted-Kabsch rotation estimator.

The core provides the global COM proposal and a `[B,59,N,128]` physical hidden
trajectory. Boundary messages modify those features and contribute a bounded
COM residual. Rotation is recovered from pointwise evidence using weighted
Kabsch rather than by accumulating an unconstrained matrix prediction.

The global checkpoint is supplied as a frozen input to the deformation stage.
Its complete standalone training procedure is specified below. None of its
losses or parameters is active while interaction and deformation are trained.

#### 4.1.1 Physical-trunk training data

The physical trunk is trained before the material-routing and deformation
stages. It starts from random neural weights and uses the frozen paired
multi-boundary manifest:

```text
data/manifests/rigid_multiboundary_v2.json
```

The training split contains 198 UID-disjoint objects: 99 pure-rigid and 99
soft-inclusive. The validation split contains 13 objects from each cohort. Each
retained UID has floor and box environments and multiple clean impulse
rollouts. The sealed test split is not loaded during training, debugging,
checkpoint selection, or threshold calibration.

Sampling is balanced 1:1 between rigid and soft-inclusive cohorts and uniform
by UID, with 120 draws per epoch. Material/cohort identity controls sampling
and reporting only; it is not an input feature. Training across both cohorts
teaches the trunk a common causal COM and rotation proposal before the material
gate chooses how that proposal should be used.

#### 4.1.2 Physical-trunk supervision

Ground-truth future point trajectories are converted into canonical targets:

- masked future COM `c_target`;
- best-fit proper rotation `R_target` for every valid frame;
- a rotation-validity mask;
- canonical reference geometry and object radius.

The COM terms use Smooth-L1 with `beta=0.01` after division by object radius:

```text
L_position     = Huber((c_pred - c_target) / r)
L_velocity     = Huber((Delta c_pred - Delta c_target) / r)
L_acceleration = Huber((Delta2 c_pred - Delta2 c_target) / r)
L_key_horizons = Huber((c_pred - c_target) / r)
                 at frames 1, 8, 16, 30, 40, and 59
```

The rotation terms use the geodesic distance on `SO(3)`, divided by `pi` so
that it has a bounded scale comparable to the normalized COM loss:

```text
L_geodesic    = mean_valid(geodesic(R_pred, R_target) / pi)
L_rotation_key = the same loss at frames 1, 8, 16, 30, 40, and 59
```

`L_rigid_fit` measures radius-normalized Smooth-L1 point error after applying
the predicted versus target rotation to the canonical reference shape. It is
active only for pure-rigid objects. The loss implementation supports an
event-weighted rotation term, but the physical-trunk training call supplies no
event weights, so `L_rotation_event = 0` for this checkpoint.

The optimized objective is therefore:

```text
L_COM = L_position + 0.25 L_velocity + 0.10 L_acceleration
                    + 0.25 L_key_horizons

L_rotation = L_geodesic + 0.25 L_rotation_key + 0.25 L_rigid_fit

L_physical = L_COM + 2 L_rotation
```

All global-trunk parameters—including the physical core, boundary graph,
boundary-conditioned COM head, boundary-to-point projection, and weighted-
Kabsch evidence network—are optimized jointly from this one objective. There
is no deformation loss and no material-gate loss in this stage.

#### 4.1.3 Physical-trunk optimization and selection

The physical-trunk training recipe is:

| Setting | Value |
|---|---:|
| Initialization | random |
| Seeds run | 42 and 123 |
| Optimizer | AdamW |
| Learning rate | `2e-4` |
| Weight decay | `1e-4` |
| Gradient accumulation | 4 |
| Gradient clipping | global norm 1.0 |
| Draws per epoch | 120 UID- and cohort-balanced |
| Epoch safety cap | 300 |
| LR plateau patience | 5 epochs |
| LR plateau factor | 0.5 |
| Minimum LR | `1e-6` |
| Early stopping | 30 non-improving validation epochs |

After every epoch, the same `L_physical` objective is evaluated on the
UID-disjoint validation set. The checkpoint with the lowest validation loss is
saved atomically as `best.pt`; `latest.pt` also stores optimizer, scheduler,
history, and resume state. The downstream material-routed deformation run uses
the seed-42 physical checkpoint and never updates it.

#### 4.1.4 Outputs handed to downstream layers

Once frozen, the trunk produces four quantities used by this architecture:

- global COM trajectory `[B,59,3]`;
- global proper rotation matrices `[B,59,3,3]`;
- global rigid point proposal `[B,59,N,3]`;
- pointwise physical hidden trajectory `[B,59,N,128]`.

The material router selects or corrects the pose. The 128-dimensional physical
hidden trajectory always comes from the frozen global trunk and is supplied to
both the rigid contact expert and the trainable interaction encoder.

### 4.2 DINO-only material gate

Class: `CausalDinoOnlyGate`

Contract:

```text
causal_dino_only_material_gate_v3
```

For every object, valid observed pointwise DINO descriptors are reduced to
their masked mean and standard deviation. If the pointwise descriptor width is
`D`, the resulting object descriptor has width `2D`. No geometry, radius,
force, physical hidden state,
boundary response, future trajectory, or expert output enters the gate.

The classifier is:

```text
LayerNorm
-> Linear(dino_feature_dim, 64)
-> SiLU
-> Dropout(0.1)
-> Linear(64, 1)
-> sigmoid
```

It returns `p_soft`. The frozen gate checkpoint was trained with binary
cross-entropy on rigid versus soft labels. Training uses one equally weighted
example per UID/environment; threshold calibration audits all validation
rollouts.

Two conservative thresholds are stored in the gate metrics artifact:

```text
p_soft <= rigid_threshold  : confident rigid, route 0
p_soft >= soft_threshold   : confident soft, route 1
otherwise                  : uncertain, route 2
```

The thresholds are dependencies of the deformation checkpoint and are recorded
in its metadata.

### 4.3 Confident-rigid V3 linear contact expert

Class: `UnifiedSE3ContactCorrectorV3`

Loaded stage:

```text
unified_se3_contact_v3_linear
```

Although the module class contains linear and angular parameter groups, this
architecture loads a **linear-only** checkpoint. It
receives global COM/rotation, reference geometry, physical hidden features,
object radius, observed COM, and planar boundaries.

At each future frame it:

1. estimates proposal velocity and boundary proximity;
2. builds Gaussian contact weights from normalized point-to-plane distances;
3. selects the strongest three boundary interactions;
4. pools boundary normals, contact arms, torque-like features, and physical
   hidden state;
5. recurrently predicts a gated velocity correction;
6. applies deterministic multi-plane non-penetration projection.

No learned angular residual is applied. Both routed branches retain the global
weighted-Kabsch rotation.

The expert is frozen during deformation training. Its checkpoint-training
objective used post-contact point/COM error, penetration, support gap,
pre-contact change,
velocity matching, rest velocity, tangential rest velocity, and terminal drift:

```text
L_linear = L_post_contact
         + 10 L_penetration
         + 5 L_contact_gap
         + 0.25 L_pre_contact_change
         + L_velocity_match
         + 5 L_rest_velocity
         + 5 L_tangential_rest_velocity
         + 2 L_terminal_drift
```

Only the shared input, linear recurrent state, velocity-delta head, and linear
activation gate were trainable for this checkpoint. The angular branch
remained inactive. These losses are not part of the new deformation objective.

### 4.4 Routing and pose semantics

The router executes the frozen global model and V3 rigid expert, then selects:

```text
route 0, confident rigid:
    COM/position = V3 linear contact output
    rotation     = global weighted-Kabsch rotation

route 1, confident soft:
    COM/position = frozen global proposal
    rotation     = global weighted-Kabsch rotation

route 2, uncertain:
    COM/position = frozen global proposal
    rotation     = global weighted-Kabsch rotation
```

Soft and uncertain objects intentionally share the same pose semantics. The
uncertain branch is an abstention policy, not a third learned expert.

## 5. Trainable interaction layer

Class: `V5InteractionEncoder`

Contract:

```text
v5_generic_boundary_interaction_v1
```

The interaction encoder is freshly initialized and trained against the routed
pose produced by the frozen upstream components.

### 5.1 Per-point, per-frame features

For each valid query point and future frame, the encoder receives:

- radius-normalized reference coordinate `q/r`: 3 channels;
- radius-normalized routed position `x_routed/r`: 3 channels;
- minimum signed distance to an active boundary divided by radius: 1 channel;
- elementwise product `(q/r) * (x_routed/r)`: 3 channels;
- frozen global physical hidden feature: 128 channels.

This produces 138 input channels in the current configuration. The input
projection maps them to 128 dimensions.

### 5.2 Interaction backbone

The projected features pass through four residual MLP blocks:

```text
x -> x + Linear(256,128)(Dropout(SiLU(Linear(128,256)(LayerNorm(x)))))
```

Invalid points are zero-masked after the input projection and after every
block. The resulting `[B,59,N,128]` tensor is the interaction latent used by
the deformation reader.

### 5.3 Retained diagnostic heads

The contact head is:

```text
LayerNorm(128) -> Linear(128,1)
```

It predicts pointwise contact logits. In the historical supervised interaction
stage its target is derived from target points' minimum boundary gap, using a
contact tolerance of `0.01 * radius`, with masked binary cross-entropy:

```text
L_contact = BCEWithLogits(contact_logits, contact_target)
```

The event-time head first mean-pools valid point latents, then applies:

```text
LayerNorm(128) -> Linear(128,128) -> SiLU -> Linear(128,1) -> tanh
```

In the historical supervised interaction stage it predicts normalized event
time in `[-1,1]`, where derived contact onset maps toward `-1` and the centre
of peak deformation maps toward `+1`. Invalid sequences are masked and the
loss is Smooth-L1:

```text
L_time = SmoothL1(predicted_event_time, target_event_time)
```

These heads remain in the module and checkpoint for architectural compatibility.
They are not directly supervised by the selected causal directional v2 loss.
Contact and target event time are never inference inputs. Most importantly,
the predicted event time is not used by the selected v2 memory reader; the
deterministic routed-COM envelope clock replaces it in training and inference.

## 6. Trainable memory-first deformation layer

Class: `V5MemoryFirstModule`

The whole module—including the compact source encoder and deformation
reader—is freshly initialized and jointly trained with the interaction encoder.

### 6.1 Pure-soft Single-0 mechanical bank

The bank contains 61 training soft-object UIDs. For each UID it stores
rollout zero at three event phases:

```text
phase 2: deformation onset/contact
phase 3: compression
phase 4: peak deformation
```

Each source phase contains canonical coordinates, canonical deformation,
contact, point validity, and DINO features. Source coordinates and deformation
are normalized by source radius before encoding.

The bank is a frozen data artifact, not a learned parameter checkpoint. Its
content SHA-256 is protected in training metadata.

### 6.2 DINO retrieval

Query retrieval uses the L2-normalized mean of valid pointwise DINO features.
Every bank UID has a corresponding normalized mean descriptor. Cosine distance
selects the three nearest UIDs.

For training queries, the query UID is excluded from its candidates. Validation
queries retrieve only from the training bank. DINO selects memory sources but
is not passed directly into the source encoder, interaction encoder, or
deformation decoder.

### 6.3 Compact source encoder

Class: `CompactSourceEncoder`

For every retrieved UID and phase, the source encoder concatenates:

```text
normalized canonical coordinate : 3
normalized canonical deformation: 3
contact                          : 1
total                            : 7 channels
```

A linear layer projects source points to width 128. Thirty-two learned query
tokens cross-attend to valid source points using four-head attention. A
LayerNorm–Linear–SiLU output block produces 32 mechanics tokens per phase.

For top-3 retrieval and three phases, the pre-interpolation representation has
shape:

```text
[batch, 3 retrieved UIDs, 3 phases, 32 tokens, 128 channels]
```

### 6.4 Selected phase interpolation

The deterministic routed-COM phase clock linearly interpolates the three token
sets:

- `[-1,0]`: interpolate phase 2 to phase 3;
- `[0,1]`: interpolate phase 3 to phase 4.

This creates time-varying memory with shape
`[B,59,3,32,128]`.

The stored source phases retain their historical labels: contact onset,
compression, and peak deformation. The selected clock maps the routed-COM
minimum to interpolation coordinate `0`, so the learned source encoder and
reader adapt jointly to this reparameterization. Consequently, semantic
alignment between named stored phases and the deterministic interpolation
coordinate remains an explicit audit item even though the selected validation
result is successful.

### 6.5 Memory-first reader

Class: `MemoryFirstReader`

The query at every point and frame is:

```text
[normalized reference coordinate (3), interaction latent (128)]
= 131 channels
```

A linear projection maps the query to width 128. Four-head cross-attention
attends to the 96 interpolated tokens (three UIDs times 32 tokens). The decoder
is:

```text
LayerNorm(256)
-> Linear(256,128)
-> SiLU
-> Linear(128,3)
```

The model subtracts the decoder response obtained with zero attended memory:

```text
d_normalized = tanh(
    decoder([query, attended_memory])
  - decoder([query, zero_memory])
)
```

This prevents a query-only decoder from masquerading as memory-conditioned
deformation. If memory is absent, the reader returns exact zero.

The result is bounded to one radius in normalized space, scaled by query
radius, masked, and zero-centred across points:

```text
d = centre_zero(mask * radius * d_normalized)
```

There is no independent deformation base, direct mechanics-field copy,
amplitude head, FiLM reader, or material-probability multiplier.

## 7. Training methodology

### 7.1 Dataset and sampling

Manifest:

```text
data/manifests/deformation_pure_cohorts_v1_candidate.json
```

Only the `soft_body` family is loaded for training and validation. The current
manifest supplies 61 pure-soft training UIDs and 13 pure-soft validation UIDs.
Training uses UID-uniform sampling with 320 draws per epoch, preventing UIDs
with more rollouts from dominating optimization.

The sealed test split is never loaded.

Every soft example is still passed through the frozen material gate. Routes 1
and 2 are accepted. If a labelled-soft example is assigned route 0, training
raises an error instead of training deformation across the confident-rigid
contract.

### 7.2 Frozen and trainable parameters

| Component | Initialization | During deformation training |
|---|---|---|
| Global physical trunk | supplied global checkpoint | frozen, eval mode |
| DINO material gate | supplied material-gate checkpoint | frozen, eval mode |
| V3 linear rigid expert | supplied linear-contact checkpoint | frozen, eval mode |
| Routing thresholds | gate metrics artifact | immutable metadata |
| Interaction encoder | random, seed 42 | trainable |
| Compact source encoder | random, seed 42 | trainable |
| Memory-first reader | random, seed 42 | trainable |
| Single-0 bank contents | audited data artifact | immutable inputs |

The optimizer sees only parameters with `requires_grad=True`. Frozen modules are
also hash-snapshotted and checked after every epoch.

### 7.3 Selected causal directional objective

The selected v2 objective does not compare predicted deformation against the
ground-truth deformation field, ground-truth COM, or ground-truth rotation.
It derives a normalized compression envelope `e_t` only from the frozen routed
COM height above the floor. Its minimum routed-COM height is the causal peak.
The requested RMS deformation magnitude is `0.05 * radius * e_t`.

The deterministic memory phase clock is derived from the same envelope:

```text
compression, through causal peak: phase = envelope - 1    # -1 -> 0
observed restoration:             phase = 1 - envelope    #  0 -> +1
```

This clock replaces the learned interaction `event_time` for phase-token
interpolation in both v2 training and inference. It prevents the reversed,
nearly object-independent clock observed in directional MVP v1.

For a soft query, the selected objective is:

```text
L_total = 1.00 L_envelope
        + 1.00 L_peak_band
        + 0.50 L_compression_direction
        + 0.50 L_restoration_velocity
        + 0.50 L_preimpact
        + 0.25 L_conditional_terminal
        + 0.10 L_temporal
        + 0.03 L_spatial
        + 0.10 L_strain_cap
        + 0.25 L_contact_energy_shortfall
```

The terms have the following roles:

- `L_envelope` matches per-frame RMS deformation to the 5%-radius causal
  envelope;
- `L_peak_band` keeps the maximum within a 10% band around that scale;
- compression displacement points radially inward on the floor-facing lower
  quartile of the routed canonical shape;
- restoration supervises outward deformation velocity, not outward absolute
  displacement, thereby avoiding overshoot beyond the rest shape;
- pre-impact deformation is suppressed before the first non-trivial envelope
  frame;
- terminal zeroing is active only if the routed COM envelope has actually
  returned below `0.05`; a sequence ending near maximum compression is not
  forced to restore outside the observed horizon;
- temporal loss penalizes normalized velocity and acceleration;
- spatial loss regularizes displacement differences across reference-graph
  neighbours;
- strain cap penalizes edge or radial expansion beyond 2% of the rest shape;
- the floor-facing band must carry at least 25% of compression-phase
  deformation energy.

The objective uses no future solver deformation as a target. Visual
plausibility relative to the frozen causal pose is the selection principle.

### 7.4 Optimization, selection, and plateau policy

The selected launcher uses seed 42, AdamW, initial learning rate `3e-4`, weight
decay `1e-4`, four-step gradient accumulation, 320 UID-uniform draws per epoch,
a 120-epoch safety cap, LR reduction after three non-improving validation
epochs, minimum LR `1e-6`, and early stopping after 20 non-improving epochs.
The lowest composite validation loss selects `best.pt`.

### 7.5 Historical ground-truth-vector baseline

The remainder of this section records the original v1 objective for
reproducibility. It is not the selected deformation objective.

#### Historical canonical targets and event selection

Training targets are canonical non-rigid displacement fields derived by
separating target COM and rigid rotation from point motion. Losses operate on
valid-rotation frames and the event phases 2, 3, and 4 only. This focuses the
deformation objective on contact, compression, and peak response.

#### Historical total training loss

For a soft query, the implemented objective is:

```text
L_total = L_vector
        + 0.5 L_amplitude
        + 0.5 L_direction
        + 0.01 L_contact
        + 0.05 L_time
```

`L_vector` is event-stabilized deformation MSE. For each episode:

```text
target_energy = mean_valid ||d_target||^2
scale = target_energy + (0.01 * radius)^2
L_vector = mean_episode(
    mean_valid ||d_pred - d_target||^2 / stop_gradient(scale)
)
```

The radius floor stabilizes examples with small deformation without removing
target-relative normalization.

`L_amplitude` compares event-phase RMS amplitude to the target:

```text
amplitude_fraction = RMS(d_pred) / RMS(d_target)
L_amplitude = SmoothL1(amplitude_fraction, 1; beta=0.1)
```

`L_direction` compares flattened event-phase deformation vectors:

```text
cosine = cosine_similarity(d_pred, d_target)
L_direction = mean(1 - cosine)
```

Because this stage samples only soft examples, no cohort-balancing multiplier
is applied to the objective.

During validation, `L_contact` and `L_time` are reported only indirectly through
the learned representation; they are not added to the validation selection
score. The validation scalar is the vector/amplitude/direction objective.

#### Historical optimization and plateau policy

The launcher uses:

| Setting | Value |
|---|---:|
| Seed | 42 |
| Optimizer | AdamW |
| Initial learning rate | `3e-4` |
| Weight decay | `1e-4` |
| Gradient accumulation | 4 |
| Gradient clipping | global norm 1.0 |
| UID-uniform draws per epoch | 320 |
| Epoch safety cap | 120 |
| LR plateau patience | 3 epochs |
| LR plateau factor | 0.5 |
| Minimum LR | `1e-6` |
| Early-stopping patience | 20 non-improving selections |

Checkpoints are written atomically. `latest.pt` contains model, optimizer,
scheduler, history, protected hashes, and resume state. `best.pt` contains the
best selected model.

#### Historical checkpoint selection

The intended shape constraints are:

```text
soft amplitude fraction >= 0.40
soft direction cosine   >= 0.35
```

Selection proceeds as follows:

1. a feasible epoch outranks every infeasible epoch;
2. among feasible epochs, lower soft vector loss wins;
3. before feasibility, lower normalized amplitude-plus-direction shortfall
   wins;
4. the composite validation loss breaks remaining ties.

The LR scheduler observes the composite validation score, while early stopping
counts epochs that fail to improve the constraint-aware selection key.

Reported validation diagnostics include vector loss, amplitude loss and
fraction, direction loss and cosine, route fractions, and per-UID deformation
loss with mean, median, p90, and worst UID summaries.

## 8. Inference pipeline

### 8.1 Implemented components

The repository currently implements and validates:

- loading and freezing the material-routed rigid path;
- deterministic material routing;
- global pass-through for soft/uncertain objects;
- training-time execution of interaction and memory-first deformation on those
  routed poses;
- resumable downstream checkpoints.

### 8.2 Required end-to-end composition

Deployment inference should execute:

```text
1. Run frozen global physical trunk.
2. Compute p_soft from observed DINO features.
3. Run/select routed causal pose:
     route 0 -> V3 linear COM/position + global rotation
     route 1/2 -> global COM/position/rotation
4. If route 0:
     output routed rigid position unchanged;
     do not run interaction, retrieval, source encoding, or deformation.
5. If route 1 or 2:
     run interaction encoder from routed global pose;
     retrieve top-3 bank UIDs using query DINO;
     derive the deterministic phase clock from routed COM/floor envelope;
     encode/interpolate mechanics tokens using that causal phase clock;
     predict canonical deformation;
     reconstruct world points with routed COM and rotation.
```

Formally:

```text
if route == 0:
    x_final = x_v3_linear
    d_final = 0
else:
    d_final = deformation_reader(interaction(global_pose), retrieved_memory)
    x_final = reconstruct_positions(global_com, global_rotation, q, d_final)
```

The route probability and route ID are logged but are not deformation-reader
features. The learned interaction event-time head is not used for selected-v2
memory interpolation.

### 8.3 Current inference limitation

`MaterialRoutedSoftMemoryFirstStage` is currently a training container and does
not define the complete branch-and-reconstruct `forward` method described
above. Consequently, a trained `best.pt` is a research checkpoint until a
deployment loader:

- reconstructs the exact architecture contract;
- verifies router, threshold, bank, and downstream hashes;
- performs rigid bypass without evaluating deformation for route 0;
- reconstructs deformed world-space positions for routes 1 and 2;
- provides route-stratified validation tests.

This missing wrapper does not change the training computation, but it must be
implemented before claiming a deployable end-to-end model.

## 9. Checkpoint and provenance contract

The downstream checkpoint protects:

- architecture contract
  `v5_material_routed_causal_directional_memory_first_v2`;
- the full frozen `material_routed_rigid_path_v2` module hash;
- global checkpoint seed;
- rigid and soft routing thresholds;
- pure-soft Single-0 bank content hash;
- fresh interaction/deformation initialization policy;
- DINO top-3 leave-one-UID-out retrieval policy;
- deterministic causal COM-envelope memory phase policy;
- conditional terminal-restoration policy and 25% contact-energy floor;
- full configuration and optimizer options;
- confirmation that sealed test data was not used.

The loader also checks:

- global and V3 rigid checkpoints use the same seed;
- the V3 rigid checkpoint protects the selected global trunk hash;
- the gate checkpoint declares the DINO-only v3 contract.

The interaction encoder and deformation module start from fresh random
initialization under this checkpoint contract.

## 10. Known limitations and evaluation requirements

1. **Gate artifacts are external frozen dependencies.** The material-gate
   checkpoint and threshold metrics must be present and hash-verified on the
   training machine.
2. **A soft-to-rigid gate error aborts training.** This protects the route
   contract but also means training coverage depends on the calibrated gate.
3. **The memory bank is reused provisionally.** It is conceptually independent
   of the upstream pose, but its dataset and content contract should receive a
   dedicated audit before deployment claims.
4. **Retrieval causality remains to be demonstrated.** Top-3 versus
   counterfactual-memory and zero-memory panels are required to show that
   retrieved mechanics materially control deformation.
5. **Validation remains small.** Results should be reported per UID and not
   generalized to the sealed test.
6. **No rigid examples train the downstream modules.** Rigid safety comes from
   deterministic bypass, so end-to-end evaluation must explicitly test that
   route-0 output is bitwise or numerically unchanged by adding the deformation
   package.
7. **Uncertain objects use deformation.** This is intentionally conservative
   with respect to soft preservation, but uncertain rigid objects could receive
   false deformation. Route-stratified rigid/soft validation is required.
8. **Peak timing remains broad.** Magnitude reaches its near-maximum plateau
   before the routed-COM minimum on several validation UIDs even though the
   envelope correlation is high.
9. **Contact localization has a hard tail.** Mean contact-band energy exceeds
   the 25% floor, but the hardest UID remains below it and should be retained in
   every visual panel.
10. **Stored-phase semantics are reparameterized.** The routed-COM minimum maps
   to phase-clock coordinate zero while the third stored bank phase is named
   peak deformation. The jointly trained reader succeeds under this mapping,
   but phase-token ablations are still required before making a mechanistic
   interpretation of retrieval.
11. **The inference wrapper is pending.** Training completion alone is not a
   deployment promotion.

Minimum validation panels for promotion are:

- routing confusion and coverage by rigid/soft and floor/box;
- rigid trajectory equivalence before and after deformation integration;
- soft vector loss, amplitude fraction, and direction cosine;
- soft/uncertain route breakdown;
- per-UID median, p90, and worst deformation loss;
- top-3, counterfactual-memory, and zero-memory comparisons;
- penetration/contact metrics after deformed point reconstruction;
- one-time sealed-test evaluation only after architecture and thresholds are
  frozen.

## 11. Reproduction inputs

The launcher expects:

```text
config/deformation_stage1_v1.json
data/manifests/deformation_pure_cohorts_v1_candidate.json
runs/official_rigid_multiboundary_v2/global/seed42/best.pt
runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt
runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt
runs/material_routed_contact_dino_gate_v3/material_gate/seed42/metrics.json
runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt
```

From the repository root:

```bash
nohup csh -f archive/experimental_code/scripts/train_material_routed_deformation_directional_mvp_v2.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets \
  runs/material_routed_deformation_directional_mvp_v2/seed42 \
  >& runs/material_routed_deformation_directional_mvp_v2/console.log &
```

Some artifact directory names contain version or experiment labels such as
`v2`, `v3`, or `oracle_gate_v1`. These are filesystem identifiers for the exact
frozen inputs; no knowledge of another architecture is needed to use this
specification.
