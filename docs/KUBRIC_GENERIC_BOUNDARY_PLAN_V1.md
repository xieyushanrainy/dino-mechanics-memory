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

## Collider representation

Each target receives a variable set of observed-only collider tokens:

- one plane token for the floor;
- one moving-sphere proxy token for every other object in the scene;
- collider kind, relative position, normal, relative velocity, size ratio,
  signed gap and constant-velocity time-to-impact;
- no asset identity, future neighbour pose, future contact label or oracle event.

The set encoder is permutation invariant.  A future box uses the same contract
as six plane tokens.  A zero-initialised adapter connects collider context to
the selected denoiser, making the initial model exactly reproduce the floor
checkpoint before fine-tuning.

## Sequence and gates

### G0 — representation and cache

Build observed-only tokens for all 4,289 train and 1,193 validation targets,
plus audit-only future object-contact masks.  Verify cache alignment, token
permutation invariance, and plane-box compatibility.

### G1 — pooled collider-set adapter

Fine-tune the shared denoiser and collider encoder on the full training split.
Oversample object-contact targets and add trajectory supervision on interaction
frames.  Stop on an asset-disjoint validation plateau.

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
