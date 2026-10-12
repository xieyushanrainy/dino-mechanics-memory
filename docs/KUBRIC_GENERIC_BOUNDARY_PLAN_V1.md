# Kubric generic-boundary diffusion plan v1

**Budget:** eight hours; local MPS unless a run exceeds one hour or memory
requires the lab.  The sealed test remains unused for prediction targets.

## Goal

Extend the selected shared support diffusion model from an implicit floor to a
permutation-invariant collider set, while preserving the floor/support result
and learning the moving-object interactions actually present in Kubric.

## Frozen baseline

- shared checkpoint: `runs/kubric_shared_support_diffusion_v1/full_plateau_best.pt`;
- null-plan proposal followed by support-conditioned generation with shared weights;
- six-channel joint rotation/tangential-motion/clearance diffusion;
- support chart and nonnegative floor-clearance coordinate;
- 16 samples and four-vote selector for end-to-end comparison.

## Scene and boundary representation

The model ingests the observed point clouds of every object in the scene, not
one target cloud plus object proxies.  Points are grouped only long enough to
pool within each object; a second permutation-invariant attention stage pools
the variable object set.  Each point carries target-relative observed position,
observed velocity, centred rest geometry and a target-object indicator.  Asset
identity, future neighbour pose and future contact labels are excluded.

Analytic static boundaries remain a separate variable collider set:

- one plane token for the floor;
- future boxes can use six plane tokens with the same plane contract;
- the sphere summaries of other objects are retained only as auxiliary
  diagnostic geometry, never as a substitute for their point clouds.

Both set encoders are permutation invariant.  Zero-initialised adapters connect
their context to the selected denoiser, making the initial model exactly
reproduce the floor checkpoint before fine-tuning.

## Sequence and gates

### G0 — representation and cache

Build observed-only multi-object point clouds and plane tokens for all 4,289
train and 1,193 validation targets, plus audit-only future object-contact masks.
Verify cache alignment, point/object permutation invariance, exact warm-start
parity, and plane-box compatibility.

### G1 — hierarchical multi-object point-cloud adapter

Fine-tune the shared denoiser, point/object set encoder and plane encoder on the
full training split.  Oversample object-contact targets and add trajectory
supervision on interaction frames.  Stop on an asset-disjoint validation
plateau.

Promotion requires a contact-cohort improvement in COM or rotation without a
material regression on no-object-contact targets, floor penetration, floating,
rest speed, spike rate or terminal support.

### G2 — step-level dynamic collider attention

Run only if G1 shows useful contact signal but insufficient interaction gain.
Expand constant-velocity collider geometry across future time and inject it into
the temporal denoiser per frame.  Initialise the new residual path at zero.

### G3 — contact-plan extension

Run only if G2 exposes a resting/contact-timing defect.  Diffuse an object-contact
activation/onset alongside the existing floor support plan.  Do not add external
projection or oracle inference.

## Evaluation panels

- all validation targets;
- no future object contact;
- future object contact;
- future contact absent from the two observed frames;
- simultaneous multi-neighbour contact;
- floor-only regression panel.

Report best-of-16 and selected COM/rotation, floor validity, floating, rest,
spikes, and contact-cohort trajectory error.  Generic-object penetration is
reported only as an audit metric because sampled point clouds do not provide an
exact signed interior.

Each completed gate receives a results document and a separate commit.
