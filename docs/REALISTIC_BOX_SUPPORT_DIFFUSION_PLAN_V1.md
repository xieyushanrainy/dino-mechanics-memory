# Realistic floor/box support diffusion and learned ranking plan v1

## Material Passport

- Origin Skill: academic-research-suite experiment-agent
- Origin Mode: plan + run + validate
- Origin Date: 2026-10-13
- Verification Status: IN PROGRESS
- Sealed Test Used: no

## Goals

1. Extend the selected realistic floor diffusion model to wall and six-plane box
   contact while retaining learned-only inference and floor performance.
2. Generalize geometrically to translated, expanded and moderately shrunken
   axis-aligned boundaries rather than memorizing the training box dimensions.
3. Learn an observation-conditioned candidate ranking head while retaining the
   established physics score as a hard validity constraint.

## Data and controls

The existing rigid multi-boundary v3 cache contains 4,137 training and 208
validation trajectories, split approximately equally between paired floor and
box simulations. Validation objects are disjoint from training objects; the
sealed test split remains unavailable for development.

The floor-only checkpoint
`runs/realistic_floor_support_diffusion_v1/R3_shared_plateau_best.pt` is the
preservation baseline. Evaluation always reports floor and box separately, plus
single-plane, edge and corner contact panels. Fixed-box accuracy and validity are
separate from counterfactual resized-box validity, for which no trajectory ground
truth exists.

## Architecture

### Boundary-native coordinate chart

The six diffusion channels remain joint rotation and COM coordinates. For each
world axis, the supplied unordered plane set determines the coordinate type:

- no plane: normalized COM increment;
- one inward plane: nonnegative softplus clearance;
- two opposing planes: increments in sigmoid-logit position inside the
  rotation-dependent feasible interval.

The bounds are recomputed from the generated rotation and canonical surface
points at every decoded frame. A floor is therefore exactly the existing
one-sided chart; a wall adds one-sided clearance; and a box uses bounded
coordinates. Plane offsets are consumed at decoding time, so changing box size
changes the generated world trajectory without a completed-path projection.

An unordered plane encoder receives normal, observation-relative offset and
observed surface gap. Its zero-initialized connection preserves the floor model
at initialization and lets training learn boundary-conditioned motion.

### Learned candidate ranking

The ranking head sees only deployable evidence: the frozen observation condition,
boundary context, the candidate latent/trajectory summary, and physics diagnostics.
Training candidates are labelled by their future trajectory error on training
episodes. At inference, candidates must first pass the existing consensus and
physics-validity constraints; the learned head ranks only the admissible set.
This prevents the likelihood model from trading penetration or floating for
ground-truth similarity.

## Sequential experiments

### B0 — chart feasibility audit

Require near-machine-precision encode/decode reconstruction on bounded axes and
within the preserved floor chart's established clearance range, plane-order
invariance, zero decoded penetration for feasible fixed and resized boxes, and
an explicit count of edge/corner supervision. Report the inherited clipped
free-flight floor reconstruction error separately rather than hiding it.

### B1 — fixed-boundary transfer

Warm-start the floor checkpoint, add the plane-set adapter, and fine-tune on
paired floor/box trajectories. Select by a validation objective combining box
trajectory loss, box penetration/floating/rest, and a floor-regression guard.

### B2 — boundary generalization

Train or fine-tune with translated and 0.8--1.25x resized boundary coordinates in
the native chart. Evaluate the fixed box against ground truth and unseen sizes
for validity, contact response and continuity. Do not claim counterfactual
trajectory accuracy without simulator ground truth.

### R1 — observation-conditioned ranking

Generate candidate banks on training objects, fit a pairwise/listwise ranker to
trajectory quality, and evaluate on validation objects. The physics constraint
is unchanged. Promotion requires improved selected rotation or COM on validation
without worsening penetration, floating, rest speed, spike rate, or consensus
coverage.

Each completed experiment receives its own results document and commit.
