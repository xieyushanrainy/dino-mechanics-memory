# Rotation failure diagnosis v1

## Material passport

- Origin workflow: code and dataset audit, no training run executed
- Recorded: 2026-08-26
- Verification status: `MEASURED_FROM_DATA_AND_SAVED_ARTIFACTS`
- Scope: rotation in the frozen shared global physical trunk
  (`runs/official_rigid_multiboundary_v2/global/seed42/best.pt`) and its
  downstream consumers
- Sealed test used: no. Every measurement below uses the validation split of
  `data/manifests/rigid_multiboundary_v2.json`.
- Not verified by a forward pass: no PyTorch runtime was reachable during this
  audit. Statements about the trained model come from saved metric JSON and
  from directly parsed checkpoint tensors, not from fresh inference.

## Symptom under investigation

Predicted rotation is much less dramatic than ground truth for both rigid and
soft objects, and objects frequently come to rest balanced at an implausible
angle instead of rotating and settling onto the boundary.

## Summary of findings

| # | Finding | Severity | Evidence |
|---|---|---|---|
| A1 | Per-point ballistic extrapolation destroys trunk input geometry for rotating objects | severe | measured, section 2.1 |
| A2 | The boundary graph is evaluated at a discarded rotation, and that rotation head is effectively untrained | severe | checkpoint tensors, section 2.2 |
| B1 | The trunk trains on the geodesic loss; the ancestor design trained on chordal | severe | code, section 3.1 |
| B2 | No angular-velocity or angular-acceleration term exists in the global objective | severe | code, section 3.2 |
| C3 | Nothing corrects rotation at contact; non-penetration is translation-only | severe | validation metrics, section 4.3 |
| C4 | No resting-pose or static-stability objective exists | moderate | measured, section 4.4 |
| A3 | `rotation_event` (weight `0.50`) is never supplied and is inert | moderate | code, section 2.3 |
| A4 | No rotation metric is logged; selection uses one combined scalar | moderate | run history, section 2.4 |
| B3 | Uniform frame averaging, and the ancestor's rigid/soft family weight is absent | moderate | code, section 3.3 |
| C1 | Rotation gradients reach the network only through an SVD backward | moderate | code, section 4.1 |
| C2 | No angular dynamics in the deployed path | moderate | code, section 4.2 |
| A5 | `weighted_kabsch` re-admits masked points through `clamp_min(1e-6)` | minor | code, section 2.5 |
| A6 | Forward-hook feature capture inside `torch.utils.checkpoint` | minor | code, section 2.5 |

Explicitly ruled out by measurement: Kabsch target degeneracy, rigid target
noise, the `max_offset=1.0` representational ceiling, and masked-point
contamination on this dataset. See section 5.

## 1. Dataset facts that invalidate transferred conclusions

Several rotation conclusions in `docs/archive/` and in the upstream
`mpm-DINO-poc` v42/v43 records were derived on a dataset whose rotation
statistics differ from `rigid_multiboundary_v2`. They must not be carried over
without re-measurement.

Measured on the 416 validation episodes of `rigid_multiboundary_v2`:

| Quantity | Value |
|---|---:|
| Target rotation at H59, mean | `61.29` deg |
| Target rotation at H59, median | `44.58` deg |
| Target rotation at H59, p90 | `166.80` deg |
| Target rotation, mean over all future frames | `49.17` deg |
| Target rotation, mean over all future frames, rigid | `55.37` deg |
| Target rotation, mean over all future frames, soft-inclusive | `42.98` deg |
| Fraction of valid frames with target below `0.5` deg | `5.26` % |
| Observed `x0 -> x1` step rotation, rigid, mean | `7.29` deg/frame |
| Observed `x0 -> x1` step rotation, rigid, max | `26.61` deg |
| Observed `x0 -> x1` step rotation, soft-inclusive, mean | `0.057` deg/frame |
| Episodes still rotating above `0.5` deg/frame at the final frame | `53.1` % |

Target rotation magnitude by horizon, all episodes, degrees:

```text
   h     mean   median      p90      max
   1    4.168    0.603   12.895   30.641
   2    8.179    1.186   25.603   61.341
   4   15.019    2.366   45.388  114.278
   8   25.093    9.459   68.534  177.735
  16   49.571   33.853  114.409  174.113
  30   55.830   37.321  140.573  178.277
  40   59.550   42.064  159.726  179.998
  59   61.285   44.575  166.796  179.877
```

Two consequences.

First, the upstream finding that rotation is unidentifiable because the
observed input window contains no angular motion (maximum observed step
rotation `0.000056` deg in the v42 audit) **does not hold here for rigid
objects**. This dataset supplies `7.29` deg/frame of directly observable
angular velocity in `x1 - x0`, with a maximum of `26.61` deg. That information
is present in the model inputs and is not being exploited.

Second, the upstream framing that airborne near-identity frames dominate the
rotation average does not hold either: only `5.26` % of frames are below
`0.5` deg.

For calibration against the recorded model result, the saved rigid-cohort
post-contact rotation error is `48.21` deg
(`runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/validation_metrics.json`)
and the late-rotation error is `56.82` deg
(`runs/official_rigid_multiboundary_v2/angular_contact/seed42/rotation_metrics.json`),
against a target magnitude of roughly `55` to `62` deg. The model therefore
recovers on the order of one fifth of the required rotation.

## 2. Implementation issues

### 2.1 Per-point ballistic extrapolation destroys the trunk's geometry (A1)

`trajectory_physics.ballistic_trajectory` extrapolates **each point
independently** along its own straight line:

```python
return x1[:, None] + h * step + 0.5 * h * (h + 1.0) * acceleration
```

with `step = (x1 - x0)[:, None]` per point. For a translating body this is
correct. For a rotating body it is not a rigid motion: every point departs
along its own tangent and the cloud shears apart.

`V41TrajectorySurrogate.forward` uses that cloud as the geometric token for
every future frame, and rebuilds the graph edge features from it, including
`leng / rest_edge_lengths - 1`. All four `PhysicalBlock` layers therefore
operate on it.

Measured spread of the ballistic cloud relative to the true object radius, on
the validation split:

```text
   h  mean spread (x radius)   median      p90
   1                    1.01     1.00     1.03
   4                    1.08     1.00     1.26
   8                    1.25     1.00     1.81
  16                    1.66     1.01     3.28
  30                    2.46     1.02     5.96
  45                    3.35     1.04     8.85
  59                    4.19     1.07    11.56
```

The median stays near `1.0`, so non-rotating episodes are unaffected. The mean
and p90 diverge, so the degradation is concentrated exactly on the rotating
episodes. At H59 the trunk reasons over a configuration that is on average
`4.19` times the object's size and up to `11.56` times in the p90 case.

The physical features that the weighted-Kabsch rotation adapter consumes are
produced from this configuration.

Suggested change: build the prior as ballistic COM plus a rigidly rotated
reference shape, `ballistic_com + reference_shape @ exp(omega_obs * h)`, using
the observed step rotation. A weaker but still correct variant is ballistic
COM plus the unrotated reference shape. Either keeps the token geometry a
rigid body; the first additionally supplies the rotation prior that the
network currently has to invent.

### 2.2 The boundary graph uses a rotation the model discards (A2)

In `model.V5SharedPhysicalModel.forward`:

```python
output = self.core(**{key: inputs[key] for key in MODEL_INPUT_KEYS})
graph = self.boundary(
    output.physical_hidden, output.position, inputs["input_mask"], radius,
    **boundaries,
)
...
rotation, representation, _ = self.kabsch(
    output.physical_hidden + self.boundary_to_point(graph.point_message),
    reference_shape, observed_step, ballistic_gap,
    inputs["input_mask"], radius,
)
return replace(output, com=com, rotation=rotation, ...)
```

`output.position` is built from the core's 6D `rotation_head`. The boundary
graph computes signed distances, top-`k` plane selection and the proximity
gate at that pose. The Kabsch rotation then replaces it. So contact features
are evaluated at a pose that is not the model's rotation output, and
`core.rotation_head` receives gradient only through the boundary graph.

Checkpoint evidence from
`runs/official_rigid_multiboundary_v2/global/seed42/best.pt`:

```text
core.rotation_head.3.weight   (6, 128)   rms 0.00684   max 0.02576
core.rotation_head.3.bias     (6,)       rms 0.58716   max 1.01723
```

The final layer is zero-initialized and the bias is initialized to the
identity 6D rotation, whose rms is `0.57735`. After 296 epochs the weight rms
is `0.00684` and the bias rms is `0.58716`. The head has barely moved from
identity. Contact geometry is therefore computed close to the assumption that
the object does not rotate, while the target requires `45` to `160` deg of
rotation.

This is circular: the rotation adapter needs contact evidence, and the contact
evidence is generated from a rotation that is stuck near identity.

Suggested change: either supervise the core 6D head with the same rotation
target so the contact pose is meaningful, or run two passes (provisional
rotation, boundary graph, Kabsch, optional boundary-graph refresh), or feed
the graph the Kabsch pose directly.

### 2.3 `rotation_event` is inert (A3)

`physical_losses.compute_v42_global_losses` includes `0.50 * rotation_event`,
but `rotation_event` is only nonzero when `rotation_frame_weights` is
supplied:

```python
if rotation_frame_weights is None:
    rotation_event = rotation.new_zeros(())
```

`training.train_shared_global` never passes it:

```python
return compute_v42_global_losses(
    output_value, batch, targets,
    com_weight=options.global_com_weight,
    rotation_weight=options.global_rotation_weight,
).total
```

The only declared mechanism for emphasising impact frames contributes nothing
to the deployed trunk.

### 2.4 No rotation metric is logged (A4)

`runs/official_rigid_multiboundary_v2/global/seed42/history.json` contains 300
rows of the form:

```json
{"epoch": 1, "train": 6.9707, "validation": 7.2893,
 "learning_rate": 0.0002, "epoch_seconds": 329.03, "elapsed_seconds": 335.97}
```

There is no rotation-only quantity, so checkpoint selection at epoch 296 was
made on the combined COM-plus-rotation scalar and the rotation trajectory over
training cannot be reconstructed. Neither this repository nor the upstream
`mpm-DINO-poc` records ever computed a predicted-rotation-magnitude statistic,
so shrinkage and wrong-direction error have never been separated.

### 2.5 Minor implementation issues (A5, A6)

`rotation_kabsch.weighted_kabsch` starts with `weight = weight.clamp_min(1e-6)`.
The confidence passed in is already masked to exactly zero on invalid points,
so this re-admits them at weight `1e-6`. On this dataset the effect is nil
because no validation episode contains inactive points, but the intent of the
mask is defeated and the behaviour would change on data that has padding.
Prefer relying on the normalizer's `clamp_min` and keeping masked weights at
exactly zero.

`physical_trunk.V42RotationAwareSurrogate._physical_features` captures the
last block's output with a forward hook while `V41TrajectorySurrogate.forward`
runs that block inside `torch.utils.checkpoint(..., use_reentrant=False)`.
This works, but it holds an external reference to a tensor the checkpoint
machinery intends to discard, which partly defeats the memory saving, and it
is sensitive to future changes in checkpoint internals or in the block order.
An explicit return value would be safer than a hook.

## 3. Conflicting and misspecified losses

### 3.1 The trunk trains on geodesic, not chordal (B1)

`compute_v42_global_losses` optimizes

```python
rotation_errors = rotation_geodesic(output.rotation, targets.rotation) / torch.pi
```

`canonical_geometry.rotation_geodesic` is `acos`-based. Its gradient scales as
`1 / sqrt(1 - cosine^2)` and is unbounded at both `0` and `pi`, with the
rotation axis becoming ill-defined at `pi`. The implementation clamps the
cosine to `1 - 1e-6`, which caps the gradient magnitude near `707`.

On this dataset the p90 target rotation is `166.80` deg, so a prediction near
identity sits at an error close to `pi`, precisely in the ill-conditioned
region, on exactly the frames that matter most. `_fit` applies
`clip_grad_norm_(module.parameters(), 1.0)` with batch size 1 and gradient
accumulation 4, so a single large-rotation frame can rescale the entire
accumulated gradient and suppress every other term in the objective.

`canonical_geometry.rotation_chordal` already exists, carrying the docstring
"Smooth squared chordal SO(3) loss; geodesic remains a report metric", and the
upstream `mpm-DINO-poc` v42 and v5 global stages did train on chordal. In this
repository chordal survives only inside `unified_contact_corrector`. The trunk
objective has regressed relative to the design the comment describes.

### 3.2 There is no temporal rotation term (B2)

The global objective is:

```text
com_total      = com_position + 0.25 com_velocity + 0.10 com_acceleration
               + 0.25 com_key
rotation_total = rotation + 0.25 rotation_key + 0.50 rotation_event
               + 0.25 rigid_fit
total          = 1.0 com_total + 2.0 rotation_total
```

COM is supervised in position, velocity and acceleration. Rotation is
supervised only in absolute orientation, plus key horizons, plus an inert
event term, plus a point-space rigid-fit term. There is no angular-velocity
and no angular-acceleration term.

Rotation is therefore a per-frame independent regression against a target
distribution that is multi-modal after impact. That is a sufficient
explanation for both reported symptoms: independent per-frame regression
toward a conditional mean produces magnitude shrinkage, and the absence of any
continuity constraint permits an orientation trajectory that stops at an
arbitrary angle.

For reference, the upstream Gate 1E design used angular-velocity weight `0.50`
and angular-acceleration weight `0.25` from detached Kabsch targets, and
`unified_contact_corrector.unified_contact_loss` still computes
`angular_velocity` and `spin_preservation` terms. Neither reaches the trunk.

### 3.3 Uniform frame averaging and a missing family weight (B3)

`rotation` is a plain mean of `geodesic / pi` over valid frames. Because the
error is normalized but not squared, its gradient magnitude is nearly
independent of the angle: a `4` deg H1 frame and a `167` deg H40 frame receive
comparable weight and comparable gradient. Given the horizon table in section
1, the objective does not express that late frames carry the rotation the
model is failing to produce.

The upstream v42 objective additionally applied a family weight of `1.0` for
rigid and `0.25` for soft to every rotation term. That weight is absent here.
Rigid rotation is identifiable on this dataset (`7.29` deg/frame observable,
zero Kabsch fit residual) while soft rotation is not (`0.057` deg/frame
observable, `2.3` % of radius fit residual, chaotic post-impact outcome). A
single uniformly averaged objective across both is the same shared-objective
compromise already documented for deformation in
`docs/archive/DEFORMATION_FAILED_EXPERIMENTS.md` section 2.

### 3.4 Mixed units inside the rotation objective (B4)

`rigid_fit` is a radius-normalized Huber with `beta=0.01` on reconstructed
point positions, added at weight `0.25` to a `pi`-normalized angle. It
re-supervises the same rotation in a different metric with a different
gradient scale and a different saturation point.

## 4. Architecture assessment

### 4.1 The weighted-Kabsch rotation head (C1)

The design is sound and is an improvement on the upstream pooled-context 6D
head: it is pointwise, it produces a proper rotation by construction, its
determinant correction is correct, and its zero-initialized `motion` head
gives an exact identity at initialization.

Its two weaknesses are its inputs, covered by A1 and A2, and its backward
pass. The only gradient path into `PointwiseKabschRotation.motion` and
`.confidence` runs through `torch.linalg.svd`. SVD backward carries
`1 / (sigma_i - sigma_j)` terms and is ill-conditioned when the covariance
spectrum is close to isotropic, which is common for compact objects. There is
no direct supervision on the offset field itself.

Suggested change: add a direct auxiliary loss on the offset field against the
ground-truth canonical point motion, `offset ~= s (R_target - I)`. That
supplies a dense, well-conditioned gradient and lets the Kabsch fit act as a
forward-only projection onto SO(3).

### 4.2 No angular dynamics in the deployed path (C2)

`V42RotationAwareSurrogate` implements `rotation_dynamics` and
`contact_rotation_mode` with angular-velocity integration and fixed damping,
but `V5SharedPhysicalModel` constructs it with `rotation_attention=False` and
`rotation_dynamics=False`, and then overwrites the rotation with the Kabsch
result. The deployed model has no angular velocity, no angular momentum, no
inertia tensor and no damping. Rotation is memoryless.

Free flight is exactly `R_t = R_0 exp(omega t)`, and on this dataset `omega`
is observable for rigid objects. Not exploiting it discards the strongest
available signal.

One caution measured during this audit: naive constant-`omega` extrapolation
over the full horizon is **worse** than identity, because it keeps spinning
through contact.

```text
cohort       n    identity   const-omega     gain
all        416      49.172        63.747   -29.64 %
rigid      208      55.369        84.596   -52.78 %
soft       208      42.975        42.899     0.18 %
```

The useful structure is therefore constant `omega` until a predicted impact,
then a learned contact impulse, not unconditional angular extrapolation.

### 4.3 Nothing corrects rotation at contact (C3)

This is the direct architectural cause of the awkward resting-pose symptom.

`runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/validation_metrics.json`
reports `unified_rotation_degrees` bit-identical to
`baseline_rotation_degrees` in every panel:

```text
overall               48.214532307707344
box_edge_two_plane    58.786414604187010
box_corner_three_plane 90.031116724014280
box_single_plane      43.565497196238970
floor_only            41.971540240141060
```

The deployed V3 linear expert corrects COM and velocity only. Its
non-penetration safeguard is a deterministic multi-plane projection, which is
a pure translation. Consequently the orientation trajectory is entirely the
trunk's per-frame regression, and the projection then lifts the body until its
lowest vertex clears the plane. A translation-only projection applied to an
incorrect orientation can only park the object on whichever vertex happens to
be lowest, which is exactly the reported "balances at an awkward angle and
stops" behaviour.

The removed angular corrector did not solve it either. From
`runs/official_rigid_multiboundary_v2/angular_contact/seed42/rotation_metrics.json`,
rigid cohort:

| Stage | post-contact rotation | late rotation | false floating |
|---|---:|---:|---:|
| baseline (global) | `50.798` deg | `56.817` deg | `11.80` % |
| linear | `50.798` deg | `56.817` deg | `3.97` % |
| angular | `48.434` deg | `54.697` deg | `15.39` % |

The angular stage bought `2.36` deg of post-contact rotation while raising
false floating from `3.97` % to `15.39` %, and on the three-plane corner panel
it made rotation worse, `96.095` deg to `98.674` deg.

### 4.4 No resting-pose or static-stability objective (C4)

Measured settling behaviour on the validation split:

| Cohort | final-frame rotation | late angular speed, mean | median | p90 |
|---|---:|---:|---:|---:|
| rigid | `62.25` deg | `0.321` deg/frame | `0.015` | `0.894` |
| soft-inclusive | `60.32` deg | `2.181` deg/frame | `1.324` | `4.448` |

`30.0` % of episodes are essentially settled at the final frame
(below `0.1` deg/frame) and `53.1` % are still rotating above `0.5` deg/frame.
Rigid objects genuinely come to rest; soft ones largely do not within the
horizon.

No loss anywhere in the repository expresses static stability: that at rest,
the vertical line through the centre of mass should pass through the convex
hull of the contact points. An implausible balanced pose therefore costs the
model nothing.

## 5. Hypotheses ruled out by measurement

Do not spend further effort on these.

**Kabsch target degeneracy.** `canonical_targets` masks a frame when
`singular[1] / singular[0] < 1e-3`. Measured over the validation split, the
minimum ratio is `0.02051`, the 1st percentile is `0.0230` and the median is
`0.5738`. `0.000` % of frames fall below the gate. Target rotations are
well-conditioned.

**Rigid target noise.** The Kabsch fit residual, as a fraction of object
radius, is `0.0000` for the rigid cohort (mean, median, p90 and max all round
to zero at four decimal places) and `0.0234` mean for soft-inclusive. Rigid
rotation targets are exact; soft targets carry mild deformation contamination.

**The `max_offset=1.0` representational ceiling.** `PointwiseKabschRotation`
bounds each offset component to `1.0 * tanh(...)`, while a `180` deg rotation
of the outermost point requires an offset of magnitude `2.0`. Testing this
directly, by clipping the exact ground-truth offset field at `+/-1` and
refitting with the same weighted Kabsch:

```text
  target angle bin      n   mean target   best achievable   recovered   points clipped
            [0,15)    319          6.07              6.07      100.0 %           0.00 %
           [15,30)    186         21.68             21.68      100.0 %           0.00 %
           [30,60)    204         42.73             42.73      100.0 %           0.00 %
           [60,90)    112         72.13             72.05       99.9 %           0.32 %
          [90,120)     54        103.72            102.66       99.0 %           3.02 %
         [120,180)    165        156.05            154.49       99.0 %           6.55 %
overall                         52.03             51.72       99.4 %
```

Kabsch is robust to clipping a minority of points, so the bound costs `0.6` %
of the target angle overall and `1.0` % even in the `120` to `180` deg bin.
This is not the bottleneck. The bound does still attenuate gradients on
saturated points (`tanh'` is about `0.02` at an output of `0.99`), and
`22.5` % of frames contain at least one clipped point, so it remains a
second-order concern only.

**Masked-point contamination in `weighted_kabsch`.** No validation episode in
the sampled set contains inactive points, so A5 has no effect on the current
result.

## 6. Recommended order of work

1. Switch the trunk rotation objective from `rotation_geodesic` to
   `rotation_chordal`, and keep geodesic degrees as the reported metric only.
   This is a one-line change to `physical_losses.compute_v42_global_losses`
   and restores the design the existing docstring describes.
2. Log rotation diagnostics per epoch. In particular log **predicted rotation
   magnitude** `geodesic(I, R_pred)` against **target magnitude**
   `geodesic(I, R_target)`, split by horizon and by cohort. Until this exists,
   magnitude shrinkage and direction error cannot be separated and every
   subsequent change is unmeasurable. Add the same instrumentation to
   validation reporting.
3. Add rotation velocity and rotation acceleration terms mirroring the COM
   terms, for example weights `0.25` and `0.10` on differences of relative
   rotation logarithms, and supply `rotation_frame_weights` so the declared
   `0.50` event term stops being inert.
4. Replace the per-point ballistic prior with a rigid one, as in section 2.1.
   This is a small change with a large effect on trunk input conditioning and
   simultaneously supplies a rotation prior.
5. Make the boundary graph consistent with the model's own rotation, as in
   section 2.2.
6. Give rotation temporal state: predict per-frame angular velocity,
   initialize from the observed step rotation, integrate
   `R_t = R_{t-1} exp(omega_t dt)`, and apply contact-gated impulses. The
   upstream Gate 1E and 1F attempts at this failed on a dataset where the
   observed angular velocity was `0.000056` deg. That premise does not hold
   here and the approach deserves a fresh, instrumented test.
7. Add a rest and stability objective. On frames the model predicts as at
   rest, penalise residual angular velocity and the horizontal distance from
   the centre-of-mass projection to the convex hull of the contact points.
   This targets the awkward-balance symptom directly, and nothing currently
   penalises it.
8. Separate rigid and soft rotation supervision, or restore a family weight.
   Section 3.3 gives the identifiability argument.

Items 1, 2 and 3 are cheap and independent. Item 2 should land before items 4
onward so that their effect can be measured.

## 7. Reproduction

Every dataset measurement above was produced with NumPy only, from
`data/manifests/rigid_multiboundary_v2.json` and the referenced `sample.npz`
payloads under `new_datasets/`. No checkpoint and no PyTorch runtime is needed
to reproduce section 1, section 2.1, section 4.2, section 4.4 or section 5.

The procedures are:

- **Target rotation statistics.** For each retained rollout, take
  `m0 = active[0] & active[1]`, centre `x1` on its masked mean to obtain the
  reference shape, and for each future frame `t` compute the proper Kabsch
  rotation from the reference shape to the masked-mean-centred target, using
  the row-vector convention `R = u @ vh` with a determinant sign correction.
  The angle is `acos((trace(R) - 1) / 2)`.
- **Observed step rotation.** The same Kabsch fit applied between
  masked-mean-centred `x0` and `x1`.
- **Ballistic spread.** Reconstruct
  `ball = x1 + h * (x1 - x0) + 0.5 * h * (h + 1) * gravity * dt^2` exactly as
  `trajectory_physics.ballistic_trajectory` does, then report
  `max ||ball - mean(ball)|| / radius`.
- **Constant-omega baseline.** Take the matrix logarithm of the observed step
  rotation, scale by `h`, exponentiate, and measure the geodesic error against
  the target.
- **`max_offset` ceiling.** Form the exact offset field
  `off = s @ R_target - s` with `s` the radius-normalized reference shape,
  clip it to `[-1, 1]`, refit with weighted Kabsch, and compare angles.
- **Kabsch conditioning and residual.** Record `singular[1] / singular[0]` and
  the radius-normalized RMS distance between `reference_shape @ R` and the
  centred target.
- **Settling.** Report the final-frame angle and the mean absolute frame-to-
  frame angle change over the last ten frames.

Checkpoint tensor statistics in section 2.2 were obtained by reading
`best.pt` as a zip archive and unpickling `data.pkl` with a restricted
unpickler that maps `torch._utils._rebuild_tensor_v2` onto NumPy views of the
raw storage entries. `torch.load` gives the same values where a runtime is
available.

## 8. Scope and caveats

- No training or inference run was executed for this audit. Section 2.2's
  claim that the core 6D rotation head is close to its identity initialization
  rests on parameter statistics, not on a measured rotation output. A forward
  pass comparing `geodesic(I, R_core_6d)` against `geodesic(I, R_kabsch)` on
  validation would confirm or refute it directly and should be run first.
- The predicted-versus-target rotation magnitude statistic recommended in
  section 6 item 2 has never been computed in this repository or upstream. All
  statements about shrinkage in this document are inferred from the objective's
  structure and from the gap between recorded error and measured target
  magnitude, not measured on predictions.
- The measurements in sections 2.1, 4.2 and 5 subsample rollouts and frames
  for cost. Section 1 and section 4.4 use all 416 validation episodes and all
  frames.
- Sealed test was not loaded at any point.
