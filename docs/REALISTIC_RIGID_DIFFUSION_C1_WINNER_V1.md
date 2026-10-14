# Winning rigid-only model: B4 + C1

## Decision

The selected rigid-only deployment is:

```text
B4 step-500 boundary-aware diffusion generator
+ C1 soft-support physics consensus over 16 samples
```

This is the winning accuracy/plausibility compromise for the realistic rigid
floor/box experiments.  C1 and C2 are not separately trained generators: they
select from the same B4 candidate distribution.  C1 wins because it improves
support quality without C2's large rotation and temporal-spike regressions.

This decision applies to the project's **single rigid-object path**.  It does
not cover deformable materials or object-object interaction.  Unless a later
experiment explicitly supersedes this decision, “the rigid model” means the B4
generator with C1 selection documented here.

The selected checkpoint is
`runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt`.  Ordinary
evaluation now defaults to `--selection-policy c1-soft`; C2 remains available
as `--selection-policy c2-support-first` when support validity is a hard product
preference.

## Plain-language summary

The model observes two point-cloud frames and generates 16 possible futures for
the object's centre of mass and rotation.  A first diffusion pass proposes how
the object may move and settle.  From that proposal, inference estimates a
**resting-mode guide**: the likely resting face, whether the object settles, and
the approximate settling time.  The same diffusion network runs a second time
conditioned on that guide to generate a complete future.

The diffusion output is expressed as small rotation changes and movement
relative to the supplied floor and walls.  A deterministic, differentiable
**geometry-aware coordinate conversion** maps those values into world-space COM
positions and rotations.  It recalculates the object's extent after every
rotation, so the generated clearance is interpreted using the current object
shape and orientation.  This is a representation conversion, not a learned
contact simulator.

C1 then ranks the 16 decoded futures using persistent rest, penetration,
floating, terminal motion, temporal spikes and support quality.  It returns the
highest-scoring physically plausible trajectory.  No ground-truth future is
used during deployment.

The frozen V5 GNN trunk was itself trained with the floor/box boundary data.  It
therefore supplies a boundary-aware physical prior, not merely a generic visual
feature.  Its deterministic COM and Kabsch rotation outputs are discarded; only
its pooled hidden representation conditions diffusion.

## Architecture at a glance

```mermaid
flowchart LR
    subgraph I[Deployable observations]
      X[Two point-cloud frames<br/>x0, x1, masks, DINO, dt, gravity]
      B[Boundary plane set<br/>point, inward normal, mask]
      G[Canonical object geometry<br/>up to 512 physics points]
    end

    X --> T[Frozen V5 rigid trunk<br/>4 blocks, width 128]
    B --> T
    T --> C[Masked pooled physical state<br/>128-D condition]
    B --> P[Plane tokens<br/>normal 3 + offset/r + gap/r]

    C --> N1[Null support plan<br/>0,0,0,0,1]
    P --> D1
    N1 --> D1[Pass 1: shared B4 denoiser<br/>30-step x0 diffusion]
    G --> Q[Boundary-native SE(3) decoder]
    D1 --> Q
    Q --> H[Infer support face and<br/>persistent-rest onset]

    C --> N2[Inferred 5-D support plan<br/>body-up 3 + rest flag + onset]
    H --> N2
    P --> D2
    N2 --> D2[Pass 2: same B4 denoiser<br/>30-step x0 diffusion]
    D2 --> Q2[Rotation/support chart +<br/>boundary-native COM decoder]
    G --> Q2
    Q2 --> K[16 complete SE(3) hypotheses]

    K --> V[Physics validity<br/>feasible chart + no penetration + rest]
    V --> S[C1 soft consensus score<br/>motion + floating + 0.1 support badness]
    S --> O[Selected future<br/>59 COMs + 59 rotations + reconstructed points]
```

The two boxes labelled “Pass 1” and “Pass 2” are two calls to the **same
weights**, not two diffusion models.  Likewise, the 16 hypotheses are a sample
dimension, not 16 networks.

## Input contract

Only information available at deployment is used.

### Observation input

- two dense observed point-cloud frames, `x0` and `x1`;
- persistent-point mask and reference geometry;
- per-point DINO features and their validity mask;
- time step, gravity, local graph edges and observed finite-difference motion;
- the known boundary as an unordered set of up to six planes, each represented
  by a point, inward normal and active mask;
- the observed object's scale and a 512-point canonical physics proxy.

The frozen V5 rigid trunk consumes the observation and boundary graph.  Its
`physical_hidden` tensor is masked over valid points, summed over its 59 future
slots and normalized by the valid-point count to form a 128-dimensional
observation condition.  The trunk checkpoint is
`runs/plan_v3/seed_armA.pt`; its deterministic Kabsch output is not used as the
diffusion output.  C1 uses the trunk's learned hidden evidence only.

Each active plane becomes a five-value token:

```text
[unit inward normal xyz,
 observed COM-to-plane offset / object radius,
 observed minimum surface gap / object radius]
```

A permutation-invariant attention pool converts the plane set into a 32-D
boundary context, so plane ordering has no meaning.

### Support-plan input

The denoiser has an additional five-value condition:

```text
[body-frame support-up xyz, settles flag, normalized rest onset]
```

At training time, half the examples receive the labelled support plan and half
receive the null plan.  At inference, no labelled future is available: the
first diffusion pass uses the null plan, and its generated kinematics supply
the support face and onset used by the second pass.

## Learned generator

### Protected floor base and box residual

The B4 checkpoint is a `ProtectedBoundaryDenoiser` with 3,815,670 stored
parameters:

- **Frozen floor base:** six-channel temporal Conv1D denoiser, width 192, six
  FiLM residual blocks.  It receives the normalized 128-D observation condition
  and the 5-D support plan.
- **Trainable box residual:** another width-192, six-block temporal denoiser.
  It additionally receives the 32-D plane-set context.  Its output is added
  only when more than one boundary plane is active.
- **Protection gate:** a floor example therefore uses the frozen base exactly;
  a box uses `base + box residual`.  This prevents box fine-tuning from
  degrading the established floor model.

Both branches process the entire 59-frame future jointly.  Every residual block
uses the diffusion-timestep and observation condition through FiLM modulation.
Sampling uses a 30-step cosine schedule and deterministic `eta=0` DDIM-style
updates; diversity comes from each hypothesis's initial Gaussian draw.

### Six-channel trajectory state

For each of 59 future frames, the clean diffusion output has six channels:

1. three local SO(3) rotation-increment coordinates;
2. three COM coordinates interpreted by the boundary-native chart.

The COM meaning is axis-dependent:

- no plane on an axis: radius-normalized COM increment;
- one plane: nonnegative softplus clearance from that plane;
- opposing planes: an increment in sigmoid-logit position inside the feasible
  interval.

The decoder integrates rotation first, transforms the canonical geometry, and
recomputes the feasible COM interval from the rotated object at every frame.
This is why the model can accept translated or resized boxes without memorizing
one absolute box size.  Non-penetration is expressed by the coordinate chart;
there is no post-sampling penetration projection or seated-energy descent.

On inferred persistent-rest frames, rotation is decoded in the inferred
support-face chart.  This couples rotation, support identity and COM clearance
inside the representation rather than correcting a finished world trajectory.

### Training objective selected in B4

B4 resumes the converged B1e protected generator and adds diffusion-native
anti-slide supervision to each predicted clean trajectory:

```text
L = L_x0
  + 0.1 L_trajectory
  + 0.2 L_contact_gap
  + 1.0 L_rest_angular
  + 5.0 L_rest_tangential_velocity
  + 1.0 L_accumulated_rest_drift
```

The tangential terms act only on persistent ground-truth rest frames during
training.  They teach the denoiser to arrest motion; they do not modify samples
at inference.  Step 500 was selected because it reduced rest motion while later
training no longer delivered a material improvement.

## Deployable two-pass inference

For each of 16 hypotheses:

1. sample a preliminary trajectory with the null support plan;
2. decode it against the supplied boundary geometry;
3. enumerate stable convex-hull faces and take the face nearest the generated
   terminal orientation;
4. infer persistent rest and its onset from generated COM speed, angular speed
   and plane gap;
5. form the five-value support plan;
6. sample the final trajectory with the same denoiser conditioned on that plan;
7. decode to COM and rotation with rotation-dependent boundary clearance.

No ground-truth contact, support face, rest timing or future pose is read during
these steps.

## C1 consensus selector

C1 first identifies physics-valid hypotheses:

- boundary chart feasible at every frame;
- proxy penetration no lower than `-1e-5` object radii;
- generated kinematics contain a persistent rest event.

Its base score prefers low terminal motion, low floating gap and no rotation
spike:

```text
base = mean tail COM speed
     + mean tail angular step / 180
     + mean positive tail gap
     + maximum angular step / 180
     + 100 * invalid
```

For every candidate, C1 also obtains the terminal stable face's COM depth inside
the support polygon and area relative to the largest stable face.  These are
converted to candidate-relative percentiles:

```text
support_badness = 0.7 * (1 - depth percentile)
                  + 0.3 * (1 - area percentile)

C1 score = base + 0.1 * support_badness
```

Support remains a soft preference.  Unlike C2, C1 does not discard a
physics-valid hypothesis merely because it misses the `0.02r` depth or 5% area
audit threshold.  With at least four rest proposals, the lowest C1 score wins.
With fewer proposals, candidates vote by `(support face, rest-onset bin)` and
the best member of the plurality cluster is selected.  A zero-rest episode
falls back to the global lowest physics score.

The separately trained R5 learned ranker is **not** part of the winning C1
configuration.

## Output contract

The raw generator produces 16 hypotheses containing:

- normalized token state: `[16, 59, 6]`;
- COM trajectory: `[16, 59, 3]`;
- rotation trajectory: `[16, 59, 3, 3]`;
- plane gaps, rest mask, support face and physics diagnostics.

C1 returns one selected future:

- `COM[59, 3]`;
- `rotation[59, 3, 3]`;
- reconstructed points `COM + canonical_points @ rotation`, normally
  `[59, N, 3]`;
- validity, rest, support-margin and support-area metadata.

## Why C1 is selected over C2

On the 104 box-validation episodes, using the same B4 checkpoint, same 16
candidates and seed 1042:

| Metric | C1 soft support | C2 support first |
|---|---:|---:|
| support-valid selection | 77 / 104 | **101 / 104** |
| selected rotation error | **68.67 deg** | 76.67 deg |
| temporal spike rate | **10.58%** | 22.12% |
| selected rest speed | **0.00806** | 0.00956 |

C2 maximizes the audit threshold but often rejects a better-moving plausible
future in favour of the only broad-support candidate.  The rendered comparison
also shows that C1 usually looks at least as coherent and sometimes better.
C1 is therefore the selected general-purpose model; C2 is retained for a
deployment whose policy makes broad support a hard constraint.

C1's full audit selected a physics-valid trajectory in 208/208 validation
episodes and 187/188 sealed-test episodes.  It selected a support-valid
trajectory in 147/208 validation and 155/188 test episodes.

## Limitations

- The forecast remains highly multimodal.  Physics consensus cannot determine
  which physically plausible future matches the simulator's recorded future;
  box selected rotation error remains 68.67 degrees.
- Physics and support checks use an order-preserving 512-point proxy.  The dense
  GLB audit found missed extremal points, so proxy validity is not a guarantee
  of exact rendered-mesh clearance.
- The boundary-native chart currently assumes axis-aligned planes.  Curved and
  oblique colliders are not validated.
- C1 can only select a good support mode if the 16-sample bank contains one.
  Soft rescoring cannot create a missing face/contact mode.
- Training uses labelled support/rest supervision, although inference infers
  both quantities from generated trajectories.  This is ordinary supervised
  training, not oracle-assisted deployment.
- The result covers single rigid objects.  Deformation and object-object
  interaction are outside the selected configuration.

## Reproduction

```bash
PYTHONPATH=src:. python -m experiments.realistic_box_support_diffusion_v1.evaluate \
  --checkpoint runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt \
  --selection-policy c1-soft \
  --samples 16 \
  --support-score-weight 0.1 \
  --device mps
```

Primary evidence:

- `REALISTIC_BOX_REST_MOTION_B4_RESULTS_V1.md`;
- `REALISTIC_SUPPORT_CONSENSUS_C1_AUDIT_V1.md`;
- `REALISTIC_SUPPORT_FALLBACK_C2_RESULTS_V1.md`;
- `SUPPORT_AWARE_CONSENSUS_AND_DIFFUSION_FIX_V1.md`.
