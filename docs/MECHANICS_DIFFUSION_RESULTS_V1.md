# Learned contact-mechanics diffusion probe v1: results

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-10-11
- Verification Status: ANALYZED
- Version Label: mechanics_diffusion_v1
- Dataset: realistic rigid v3, 4,137 train / 208 validation
- Sealed test used: no

## Outcome

Neither step-updated plane attention nor the point-to-plane boundary GNN made raw
SE(3) diffusion physically valid. Both models learned contact labels and normal
support impulses, including approximately gravity-balancing rest impulses, but
those variables did not causally constrain the sampled COM and rotation.

Predicted-contact training was not run because the oracle-contact representation
gate failed. This is not a planner failure: even exact contact timing and plane
identity produced zero joint-plausible coverage.

All results use ordinary deterministic DDIM with eight samples. No clearance
decoder, projection, energy descent, sample filtering or oracle sample selection
was used.

## Models

### M1 — step-updated plane attention

The model jointly diffuses 18 channels: incremental SE(3), six per-plane contact
activations and six nonnegative normal impulses. Every denoiser call estimates a
clean pose, transforms the 512 reference points, recomputes signed gaps and
velocities, and cross-attends to dynamic plane tokens. The final two pose blocks
are trainable.

### M2 — contact-augmented boundary GNN

M2 replaces plane-token attention with point-to-plane messages containing signed
gap, normal and tangential velocity, contact activation and impulse. The three
nearest planes are retained per point. M2b forces the graph message to full
strength, M2c raises the mechanics weight tenfold, and M2d replaces uniform point
pooling with proximity-weighted contact-patch pooling.

## Comparable validation results

The old C3 warm checkpoint was rescored with the new strict metric, which counts
every oracle-active plane separately. This avoids letting floor contact hide a
missed wall at a corner.

| Model | Best rot. | Spike | Invalid samples | Active-plane floating | Rest speed | Joint coverage | Contact F1 | Rest support ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw C3 oracle-contact SE(3), strict rescore | **35.94°** | — | 95.85% | **25.77%** | **0.01597** | 0.00% | — | — |
| M1 dynamic plane attention, 5k | 37.77° | 4.33% | 95.85% | 29.98% | 0.01726 | 0.00% | **0.878** | 0.82 |
| M2 mean-pooled GNN, 5k | 37.30° | 5.77% | 96.69% | 24.58% | 0.01544 | 0.00% | 0.763 | 1.12 |
| M2b forced full graph message, +2.5k | 44.88° | 5.77% | 98.44% | **22.47%** | 0.01862 | 0.00% | 0.776 | 0.97 |
| M2c full message, 10× physics, +2.5k | 53.92° | 4.81% | **94.11%** | 42.00% | 0.02241 | 0.48% | 0.798 | 1.61 |
| M2d contact-patch pooling, +2.5k | 40.56° | **3.37%** | 95.55% | 31.67% | 0.01746 | 0.00% | 0.773 | 0.94 |

The M1 invalidity value is exactly equal to the rescored raw control. M2 improves
one component at a time but never the joint event. Forcing graph messages reduces
floating but worsens penetration and rotation. Raising physics weight reduces
penetration by 2.58 percentage points, but floating rises 17.4 points, rotation
worsens by 16.6 degrees against M2, rest speed crosses the 0.02 gate, and only one
of 208 episodes has any jointly plausible sample. This is a Pareto regression,
not a pass.

## Why the boundary GNN did not solve it

### 1. Correct auxiliary mechanics are not obeyed by the pose score

M1 reaches 0.878 contact F1 and M2 predicts a rest support ratio close to 1.0,
yet their COM trajectories penetrate. The denoiser can minimize contact and
impulse channel losses without using those channels to change its six pose
outputs. The momentum residual remains large even when the impulse magnitude is
plausible.

### 2. The residual path can ignore geometry

The learned geometry scale is only 0.061 in M1 and -0.078 in M2. Forcing it to
full strength did not help; it damaged rotation and invalidity. Therefore the
small gate is a symptom of incompatible features or objectives, not the sole
cause.

### 3. Uniform graph pooling dilutes sparse support patches

Only a small fraction of reference points are near an active plane:

| Split | Mean | Median | 90th percentile |
|---|---:|---:|---:|
| train | 4.43% | 1.17% | 11.13% |
| validation | 2.92% | 0.98% | 6.45% |

Uniform averaging therefore attenuates the median validation contact patch by
about 100×. Contact-weighted pooling is measurably better than the original GNN
on invalidity and spikes, but still gives zero joint coverage. Dilution was real,
but it was not the only bottleneck.

### 4. The loss remains a soft preference on an accumulated coordinate

COM and rotation are represented as 59 incremental steps. A local score error is
integrated over the whole future, while signed-gap losses act on the reconstructed
trajectory only in the cleaner half of diffusion. Increasing their weight buys
less penetration by moving to a different bad solution: floating, poor resting
motion and degraded rotation. The model still has no structural equation making
the predicted impulse update velocity and position.

## Decision

- Reject M1 and M2 as no-projection solutions in their current residual form.
- Do not run predicted-contact continuation; oracle contact already fails.
- Keep the contact/impulse targets and the contact-patch audit as useful tools.
- The next defensible learned-only architecture must make impulse integration
  part of the state transition itself: diffuse an initial state plus per-frame
  free acceleration/contact impulse, then integrate COM from those variables.
  Geometry messages should select and parameterize impulses, not merely refine an
  independently generated COM trajectory.
- For rotation, the same transition needs angular impulse through a learned or
  geometry-derived contact lever arm. Normal impulse alone cannot determine the
  torque or final resting orientation.

This next representation is not a deterministic correction: it remains a single
unguided diffusion sample, but its generated variables are decoded through a
differentiable mechanics recurrence rather than through an unconstrained COM
increment sum.

## Artifacts

- `runs/mechanics_diffusion_v1/C3b_strict_rescore.json`
- `runs/mechanics_diffusion_v1/M1_attention_oracle.{json,pt}`
- `runs/mechanics_diffusion_v1/M2_gnn_oracle.{json,pt}`
- `runs/mechanics_diffusion_v1/M2b_gnn_oracle_direct.{json,pt}`
- `runs/mechanics_diffusion_v1/M2c_gnn_oracle_direct_w020.{json,pt}`
- `runs/mechanics_diffusion_v1/M2d_gnn_contact_pool.{json,pt}`

## Verification

- MPS smoke runs completed for both geometry modes.
- 92 repository tests pass with `PYTHONPATH=src:scripts:.`.
- The validation protocol is deterministic at fixed seed, but full training was
  not repeated with a second seed; claims are therefore architectural probe
  results rather than variance estimates.
