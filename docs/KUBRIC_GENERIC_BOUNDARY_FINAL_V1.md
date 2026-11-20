# Generic-boundary and multi-object diffusion — final handover v1

## Selected result

The selected extension is G7:

`runs/kubric_generic_boundary_v1/G7_full_best.pt`

It preserves the proven floor/rest generator and learns only a gated tangential
COM correction from the observed point clouds of all objects.  Moving-object
sphere proxies are disabled.  Static boundaries use a permutation-invariant set
of analytic plane tokens.

## What Kubric actually contains

The 1,000 audited MOVi-C/Kubric H5 scenes contain 6,499 objects, 2–10 objects per
scene, and no explicit floor, wall, box, boundary or collider arrays.  The only
defensible static boundary is the implicit horizontal floor at z=0.

The data does contain substantial moving-object interaction supervision:

- 43.92% of validation targets have future object contact;
- 11.68% of validation future frames are object-contact frames;
- 25.48% of targets have future contact absent from the two observed frames;
- 6.12% of validation targets contact at least two neighbours simultaneously;
- 77.5% of scenes contain some future object contact.

Therefore the program prioritized multi-object interaction learned from observed
point clouds.  Box support was implemented at the representation/API level as
six inward-facing planes, but was not trained or claimed as solved.

## Architecture

1. The existing pretrained target-object trunk produces the 128-dimensional
   observed target condition.
2. Each scene supplies up to ten object point clouds, 96 points per object.  A
   point carries target-relative observed position, one-step velocity, centred
   rest geometry and a target-object indicator.
3. A PointNet-style max pool forms one token per object.  Target-conditioned
   attention pools the unordered object set into one scene context.
4. A separate unordered plane-set encoder handles analytic static boundaries.
   In G7 it sees only the floor; moving objects do not use this path.
5. The selected shared floor/support denoiser is copied and frozen.
6. A zero-initialized residual denoiser reads the scene and boundary contexts.
   A learned interaction gate scales its output.
7. A hard channel mask permits changes only to the two tangential COM-increment
   channels.  Rotation increments and nonnegative floor clearance remain outputs
   of the frozen floor model.
8. Inference retains the existing two-pass null/support-conditioned diffusion and
   deployable consensus/plurality selector.

This construction is bit-exact with the selected floor model at initialization
and adds no projection, seated-energy descent, oracle contact, oracle support face
or oracle onset at inference.

## Experiment sequence

| Gate | Change | Decision |
|---|---|---|
| A0/G0 | dataset audit and multi-object point-cloud cache | pass |
| G1 | unrestricted joint scene fine-tuning | reject: rest consensus collapsed |
| G2 | frozen floor generator + gated scene residual | pass: COM gain, small rotation/rest cost |
| G3 | frame-wise constant-velocity scene geometry | reject: slower and worse than G2 |
| G4 | predicted per-frame contact plan | reject: noisy timing damaged selection |
| G5 | tangential-only protected residual | pass/current best accuracy |
| G6 | disable correction after predicted support onset | reject: no clear rest gain |
| G7 | G5 with moving-object proxies disabled | pass/selected cleaner architecture |

Every completed gate has its own results document and commit.

## Four-seed validation evidence

All numbers are means over seeds 7, 99, 1042 and 2026 on all 1,193 validation
targets, using 16 samples and deployable selection.

| Metric | shared floor | selected G7 | change |
|---|---:|---:|---:|
| selected COM RMSE | 1.34882 | 1.33340 | -1.14% |
| contact selected COM RMSE | 1.26926 | 1.25931 | -0.78% |
| no-contact selected COM RMSE | 1.41113 | 1.39144 | -1.40% |
| multi-neighbour selected COM RMSE | 1.33929 | 1.32550 | -1.03% |
| best-of-16 COM RMSE | 0.69545 | 0.68070 | -2.12% |
| contact-frame COM RMSE | 0.83514 | 0.82837 | -0.81% |
| selected rotation | 77.554 deg | 77.650 deg | +0.097 deg |
| multi-neighbour interaction rotation | 50.363 deg | 50.131 deg | -0.232 deg |
| spike rate | 5.60% | 5.39% | -0.21 points |
| floor floating | 2.196% | 2.283% | +0.087 points |
| normalized rest speed | 0.002215 | 0.002391 | +0.000176 |
| consensus approved | 33.50 | 38.25 | +4.75 episodes |

The gain is modest rather than transformative.  All four seeds improve overall
selected COM.  The 73-episode multi-neighbour panel improves on three seeds and
regresses on seed 7; its four-seed mean improves 1.03%.

## Limitations

- **Boxes/walls are representation-ready, not learned.** Kubric supplies no such
  collision trajectories.  Training on a dataset with wall/box interactions is
  required before claiming generic collider response.
- **Interaction contact is approximate.** Labels use nearest sampled surface
  distance and are conservative because clouds are sparse.
- **Only target motion is generated.** Neighbour point clouds condition the
  target trajectory; the model does not jointly generate all objects' futures.
- **Rest remains imperfect.** Mean floating and rest-speed changes are small in
  absolute terms but slightly worse than the floor baseline.
- **The gain is mostly translation.** Rotation is intentionally protected and
  remains effectively unchanged.
- **Split caveat.** Targets are asset-disjoint, but different target assets from
  the same raw scene can appear across splits as observed neighbour geometry.
- **Sealed test remains unused.** All selection was performed on validation.

## Next defensible work

1. Create or acquire trajectories with vertical planes, boxes and convex
   colliders; retain the same plane-set interface.
2. Use a scene-disjoint plus asset-disjoint evaluation protocol for multi-object
   work.
3. Jointly generate interacting objects if reciprocal motion is required rather
   than target-conditioned prediction.
4. Improve rest without changing clearance/rotation, ideally through training
   data or a learned support latent with substantially better calibration than G4.

Reproduction and inference commands are in
`experiments/kubric_generic_boundary_v1/README.md`.
