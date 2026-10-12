# Kubric support-mode diffusion probe v1: results

**Date:** 2026-10-12  
**Status:** active iterative probe  
**Dataset:** Kubric single-object, 4,289 train / 1,193 validation  
**Sealed test:** unused

## Material Passport

- Verification Status: **VERIFIED**
- Evidence: deterministic fixed-seed full-validation evaluation
- Current stage: S0 support audit complete
- Inference boundary: no projection, energy descent, guidance, or oracle selection

## S0 — exact support-polygon audit

The earlier K5b metrics established nonpenetration, low floating, and low rest
speed, but did not test whether gravity could actually be supported by the contact
patch.  S0 evaluates the exact convex-hull criterion: a resting pose is stable only
when the vertical through COM lies inside a non-degenerate polygon formed by points
within 0.05 radius of the lowest point.

Only the 95 validation episodes with labelled rest frames are included in support
metrics.  Rotation remains evaluated on all 1,193 validation episodes with eight
DDIM samples and seed 1042.

| Trajectory | Unstable rest frames | Degenerate contact | Terminal unstable | Stable sample in best-of-8 |
|---|---:|---:|---:|---:|
| ground truth | **5.49%** | **0.00%** | **5.26%** | — |
| K2 joint rotation/tangent/clearance | 97.40% | 18.42% | 98.03% | 13.68% |
| K5b frozen rotation + K2 motion | 96.82% | 18.57% | 96.58% | **21.05%** |

K5b's committed sample is terminally unstable in **98.95%** of resting episodes.
Its mean support margin is +0.657 radii, against ground truth's -0.441; negative is
inside the support polygon.  Thus K5b often places a geometrically seated, slowly
moving object on an unsupported vertex/edge or on a contact patch whose polygon
does not contain COM.

This does not contradict the previous 92.5% `joint_sample` result.  That metric
required nonpenetration, low false floating and low rest speed, but did not include
static equilibrium.

### Stable-face representation ceiling

The canonical point cloud has a median of eight statically stable support modes.
On the same 95 episodes, the stable face nearest the ground-truth terminal body-up
direction has:

- 7.04 degrees mean and 7.24 degrees median tilt error;
- 98.95% coverage within 20 degrees.

This reproduces the previous cross-dataset stable-face observation on the exact
physics cache used by K5b.  The representation has ample oracle headroom; the
generated rotation distribution almost never enters it.

### Rotation control

- K2 best-of-eight rotation: 55.32 degrees in this fixed sampling sequence.
- K5b best-of-eight rotation: 56.67 degrees, exactly reproducing the selected run.

## Decision after S0

Proceed to oracle support-conditioned diffusion.  Do not optimize another generic
rest-speed or clearance loss: those metrics are already good while exact stability
fails.  The next representation must expose the object-side support basin to the
joint rotation/tangential/clearance denoiser and oversample the 307/4,289 training
episodes that settle.

Artifact: `runs/kubric_support_diffusion_v1/S0_support_audit.json`.

