# Material-routed Memory-first deformation architecture v4

## Status and selected artifact

This document is the standalone, authoritative description of the deployed
material-routed motion and deformation architecture. No knowledge of an
earlier architecture is required.

```text
runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt
architecture: v5_material_routed_causal_directional_multibounce_memory_first_v4
selected epoch: 77
validation objective: 0.00671194
```

The model predicts future sampled 3D points from two observed frames. Material
routing first chooses an authoritative causal pose. Confident-rigid objects
retain the rigid result and bypass deformation. Soft and uncertain objects use
the frozen global pose, followed by freshly trained interaction and
Memory-first deformation layers.

The v4 deformation policy prioritizes visual plausibility. Its magnitude
follows every bounce found in the causal routed-COM trajectory; later impacts
are weaker when their preceding COM drop is smaller. It does not try to match a
ground-truth deformation vector at a ground-truth pose.

## End-to-end architecture

```text
two observed point clouds, masks, force and planar boundaries
                              |
                              v
              frozen shared global physical trunk
                 |             |              |
              global COM   weighted Kabsch   physical features
                 |             |
                 +------ global pose proposal ------+
                                                     |
observed DINO point descriptors -> frozen material gate
                                                     |
                         +---------------------------+------------------+
                         |                                              |
                  confident rigid                              soft / uncertain
                         |                                              |
              frozen V3 linear contact                 global pose pass-through
                    correction                                  unchanged
                         |                                              |
                         +------------ routed causal pose --------------+
                                                     |
                       trainable headless interaction encoder
                                                     |
routed COM + floor -> causal multi-bounce envelope -> multi-bounce phase clock
                                                     |
DINO top-3 retrieval -> frozen soft-only memory bank  |
                         |                            |
                         +---- trainable Memory-first reader
                                                     |
                                      canonical deformation offsets
                                                     |
                    routed COM + rotation + reference shape + offsets
                                                     |
                                      future 3D point trajectory
```

Routing is object-level:

```text
if p_soft <= 0.630594:
    pose = V3 linear contact-corrected pose
    deformation = 0
else:
    pose = frozen global proposal
    deformation = interaction-and-memory prediction
```

The soft threshold is `0.819128`. Scores between the thresholds abstain from a
hard decision but deliberately use the soft-safe global pass-through path.
Material labels are never inference inputs.

## 1. Shared global physical trunk

The physical trunk consumes the two observed point sets and their masks,
sampled-point geometry, force information, time step, graph neighbourhoods and
active planar boundaries. It rolls pointwise physical features forward and
produces future COM `C_t`, weighted-Kabsch rotation `R_t`, centred reference
shape `S_i`, physical hidden features, and rigid points `C_t + S_i R_t`.

### Physical-trunk training

The trunk is trained before routing and deformation. Future solver points
supply masked COM targets, valid centred correspondences supply rotation
targets, and COM plus rotation reconstruct the rigid point target. Its physical
objective trains translation, rotation and reconstructed point motion under
the same causal masks and boundary inputs used at inference.

Once selected, the trunk is frozen. Gate, rigid-expert and deformation training
must not update it. All v4 deformation timing is therefore conditioned on the
causal COM produced by this frozen model, not future ground-truth COM.

```text
runs/official_rigid_multiboundary_v2/global/seed42/best.pt
```

## 2. DINO-only material gate

The gate uses masked mean and standard deviation of observed DINO point
descriptors. It receives no future motion, radius, force, boundary response,
physical hidden state or expert prediction. Its MLP produces `p_soft`; binary
material supervision trains it independently before it is frozen.

```text
runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt
```

Recorded validation evidence includes UID AUROC `1.0`, balanced accuracy
`0.9615`, Brier score `0.02013`, and zero cross-material routing errors across
416 validation rollouts under conservative all-rollout routing.

## 3. Confident-rigid expert

Only confident-rigid routes enter the V3 linear expert. It corrects COM and
velocity and applies deterministic multi-plane non-penetration projection. It
does not predict deformation or a learned angular residual. Global
weighted-Kabsch rotation is retained.

```text
runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt
```

This route is frozen. Final deformation is explicitly zero on confident-rigid
routes, so deformation changes cannot alter authoritative rigid behavior.

## 4. Soft and uncertain pose path

Soft and uncertain objects use a parameter-free pass-through: global COM,
weighted-Kabsch rotation, reference shape and physical hidden features are
preserved. There is no learned soft pose expert. This retains global rebound
and avoids applying a rigid settling policy to an uncertain soft object.

## 5. Interaction encoder

The trainable V4 interaction encoder starts from random initialization. It is a
pointwise residual feature transform with four residual blocks. For every
future frame and sampled point it receives the concatenation of:

```text
normalized canonical reference coordinate                 (3)
normalized routed rigid point position                    (3)
nearest signed planar-boundary distance, normalized        (1)
elementwise product of the two position coordinates        (3)
frozen physical-trunk hidden feature                     (128)
```

It produces a 128-dimensional per-frame, per-point interaction latent. The
active implementation has no contact-classification head and no learned
event-time head. Neither output was consumed by causal V4 or supervised by its
loss: timing instead comes solely from the deterministic routed-COM
multi-bounce clock described in Section 7.

The encoder is optimized jointly with the deformation reader on pure-soft
examples only. Its role is to transform raw geometry, boundary proximity and
frozen dynamics into a deformation-specific query before DINO memory attention;
it does not alter routed COM or rotation.

The direct-context removal control, which supplied the same raw inputs to
memory without this learned transform, was substantially worse (`0.01127`
validation objective versus selected V4 `0.00671`). V4 therefore retains this
learned trunk while omitting the unused heads. The full record is in
`archive/INTERACTION_ABLATION_V4.md`.

## 6. Frozen DINO retrieval bank

The approved bank contains normalized source coordinates and phase-labelled
deformation tokens from soft training UIDs only:

```text
runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt
```

Masked DINO similarity retrieves three source UIDs. Training uses
leave-one-UID-out retrieval; validation and inference retrieve only from the
training bank. The bank is frozen and protected by its content hash.

## 7. Causal multi-bounce envelope and phase clock

Normalized routed-COM height is

```text
h_t = (C_t,z - floor_z) / radius.
```

Local minima are candidate impacts. For each accepted impact `k`, v4 finds its
preceding and following apex and requires an apex-to-impact drop of at least
`0.01` radius. With first accepted drop `d_1`, event scale is

```text
a_k = clamp(d_k / d_1, 0, 1).
```

A lobe rises from zero at the preceding apex to `a_k` at contact, then falls to
zero at the following apex. Overlaps take their maximum, producing envelope
`e_t`. The memory phase clock resets for every lobe:

```text
compression: phase_t = e_t - 1       # -1 -> 0
restoration: phase_t = 1 - e_t       #  0 -> +1
outside a lobe: phase_t = +1
```

The same functions construct this clock in training, validation,
visualization and inference.

## 8. Memory-first deformation reader

For every point and future frame, the reader receives the normalized reference
coordinate, interaction latent, deterministic phase coordinate, active mask,
radius and retrieved bank entries. Attention and phase interpolation combine
query features with memory tokens. The output is canonical displacement
`D_ti`, bounded in normalized space and scaled by radius.

World positions are reconstructed as

```text
X_ti = C_t + (S_i + D_ti) R_t.
```

Deformation changes shape around the routed pose; it does not replace COM or
rotation.

## 9. Selected v4 loss

For valid points, normalized RMS deformation magnitude is

```text
m_t = RMS_i(||D_ti||) / radius,
```

with desired primary peak `p = 0.05` radius. The selected objective is

```text
L_v4 = 1.00 L_envelope
     + 1.00 L_peak_band
     + 0.50 L_compression
     + 0.50 L_restoration
     + 0.50 L_preimpact
     + 0.25 L_terminal
     + 0.10 L_temporal
     + 0.03 L_spatial
     + 0.10 L_strain_cap
     + 0.25 L_contact_energy
     + 0.10 L_top_no_down
```

### Envelope and magnitude

`L_envelope` is framewise MSE between `m_t / p` and `e_t`. It supplies primary
magnitude and decay across later bounces. `L_peak_band` allows a soft ±10% band
around the 5%-radius trajectory peak.

### Direction

The lowest 25% of the reference shape along routed floor-up is the contact
band. During each rising lobe, `L_compression` aligns displacement with the
inward radial direction. During each falling lobe, `L_restoration` aligns
deformation velocity, not absolute displacement, with the outward direction.

### Zeroing and regularity

`L_preimpact` suppresses deformation strictly before the first onset.
`L_terminal` suppresses the final frame only if restoration completes within
the horizon. `L_temporal` is normalized velocity energy plus `0.25` acceleration
energy. `L_spatial` penalizes displacement differences across graph neighbours.

### Shape and contact constraints

`L_strain_cap` penalizes graph-edge and radial expansion beyond 2%; compression
is allowed. `L_contact_energy` is a squared hinge requiring 25% of rising-phase
energy in the contact band.

The highest 25% is the top band. During every compression lobe,
`L_top_no_down` penalizes only downward top displacement beyond
`0.03 * p * e_t`. Stable or upward top motion is allowed, avoiding whole-object
contraction.

No ground-truth deformation, future ground-truth COM or future ground-truth
rotation is used.

## 10. Training pipeline

1. Load and freeze the global trunk, gate and rigid expert.
2. Load and hash-check the frozen soft-only bank.
3. Construct the routed pose for each batch.
4. Reject a labelled-soft training sample if the gate routes it confident rigid.
5. Retrieve top-three bank neighbours with leave-one-UID-out protection.
6. Randomly initialize the headless interaction trunk and Memory-first reader.
7. Build the multi-bounce envelope and clock from frozen routed COM.
8. Jointly optimize only interaction and memory-reader parameters with `L_v4`.
9. Select checkpoints using pure-soft validation loss only.
10. Never load sealed test during training, debugging or model selection.

The selected run used seed 42, learning rate `3e-4`, 320 balanced draws per
epoch, accumulation 4, a 120-epoch cap, learning-rate decay after three
non-improving validation epochs, minimum learning rate `1e-6`, and early
stopping after 20 non-improving selections. Training stopped at epoch 97 and
selected epoch 77.

```csh
csh -f scripts/train_material_routed_deformation_multibounce_v4.csh \
  /path/to/new_datasets \
  runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42
```

The active launcher trains only the selected causal v4 design. Historical
contrast launchers are retained under `archive/experimental_code/scripts/`.

## 11. Inference pipeline

1. Encode the observed frames with the frozen physical trunk.
2. Compute `p_soft` from observed DINO descriptors.
3. Route confident rigid through the linear expert and soft/uncertain through
   global pass-through.
4. Return confident-rigid points with zero deformation.
5. For soft/uncertain objects, run the interaction encoder.
6. Detect routed-COM bounces and construct the amplitude-aware phase clock.
7. Retrieve top-three training-bank neighbours.
8. Predict canonical deformation and reconstruct world points.
9. For soft/uncertain routes only, deterministically project a penetrated final
   point cloud out of each active plane along its outward normal. This is a
   parameter-free feasibility safeguard, not a learned deformation model; it
   preserves relative point positions by applying a per-frame global shift.

Inference must use the deterministic multi-bounce clock, not a single-bounce
approximation. Loading verifies the architecture contract, routed-path hash and
bank content hash. For backward compatibility, selected V4 checkpoints saved
before the head cleanup may include unused head tensors; these are ignored on
load and do not affect inference.

## 12. Validation evidence

| Metric | v4 multi-bounce |
|---|---:|
| validation objective | `0.00671194` |
| causal envelope loss | `0.00443621` |
| peak deformation / radius | `0.0503502` |
| peak timing error | `0.0673` frames |
| envelope correlation | `0.967403` |
| compression-direction loss | `0.000521` |
| restoration-direction loss | `0.000893` |
| pre-impact loss | `0.0000448` |
| contact energy fraction | `0.3610` |
| spatial smoothness loss | `0.000780` |
| mean detected bounce count | `5.3846` |
| mean causal secondary-bounce scale | `0.10755` |
| median UID envelope loss | `0.002612` |
| worst UID envelope loss | `0.015735` |

### Interaction-removal check

The direct-context control removed the learned interaction transform while
keeping its raw inputs, the routed path, bank, clock and loss. It reached
`0.0112735` validation objective, versus `0.0067119` for selected V4, with less
contact-localised energy (`0.3096` versus `0.3610`) and a larger top-downward
penalty (`0.01064` versus `0.00378`). This supports retaining the learned
headless interaction trunk.

## 13. Scope and limitations

- This architecture targets deformation plausibility, not floor penetration or
  floating correction. The isolated downstream MVP for that responsibility is
  documented in `SOFT_POST_DEFORMATION_CONTACT_MVP.md`; it is not yet part of
  selected V4.
- Deformation timing inherits missed or invented impacts in frozen routed COM.
- `causal_secondary_bounce_scale` is the COM-derived target, not a direct
  predicted secondary/primary peak measurement.
- Multi-lobe correlation is stricter than a single global lobe.
- The precontact diagnostic also includes low-envelope inter-bounce gaps.
- DINO routing and retrieval can encode dataset-family shortcuts; external
  same-pipeline evidence remains necessary.

## 14. Reproducibility contract

- freeze global trunk, gate, rigid expert and memory bank;
- train interaction/deformation only on approved pure-soft training UIDs;
- preserve thresholds and uncertain global pass-through;
- preserve the six-plane boundary contract and `boundary_top_k=3`;
- use the multi-bounce clock identically in every execution surface;
- use only the 128-dimensional headless interaction latent; do not reintroduce
  contact or learned event-time heads without a consumed objective;
- log route, material probability, retrieval and protected hashes;
- reserve sealed test for explicitly authorized final evaluation;
- treat angular and learned-soft checkpoints as experiments rather than
  deployment fallbacks.
