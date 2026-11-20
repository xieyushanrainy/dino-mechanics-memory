# G0 — Kubric multi-object scene representation

## Outcome

G0 passed.  The cache contains the observed point clouds of every object in the
scene, grouped into a maximum of 10 objects with 96 sampled points per object.
It does not reduce neighbouring objects to spheres.  A separate collider-token
set represents the floor and provides a compatible analytic-plane interface for
future boxes or other static colliders.

Each scene point contains target-relative last-observed position, one-step
velocity, centred local geometry, and a target-object indicator.  Inputs use
only the two observed frames.  Future contact masks are stored strictly as
training/evaluation labels.

## Validation

- rows: 4,289 train and 1,193 asset-disjoint validation targets;
- scene tensor per target: `[10 objects, 96 points, 10 features]`;
- finite values: 100%;
- represented object range: 3–10 train and 2–10 validation;
- object counts exactly match the auxiliary collider counts for every row;
- exactly one target object is marked for every row;
- validation object-contact episodes: 43.9229%;
- validation object-contact frames: 11.6775%;
- validation multi-neighbour-contact episodes: 6.1190%;
- sealed test targets used: no.

Unit tests establish invariance to point order within an object and object order
within the scene.  They also establish bit-exact output parity between the
generic model at initialization and the selected shared floor denoiser: both new
context paths enter through zero-connected columns.

## Decision

Proceed to G1 with the hierarchical point/object set encoder.  The old
moving-sphere summary remains only an auxiliary feature; the experiment's
multi-object input is the full sampled scene point cloud.
