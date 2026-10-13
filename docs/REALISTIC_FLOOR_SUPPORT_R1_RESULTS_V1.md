# Realistic floor support diffusion: R1 clearance transfer

## Question

Does the rotation-dependent nonnegative-clearance representation from the best
Kubric floor model transfer to the pure-rigid realistic-1k cohort without
changing the architecture?

## Protocol

- Manifest: `data/manifests/realistic_floor_rigid_v1.json`
- Train/validation: 274/34 disjoint objects, 2,192/272 rollouts
- Sealed test: 34 objects, never loaded
- Horizon: 59 future frames
- Initial weights: `realistic_se3_posthoc20k.pt`
- Training: 5,000 steps, batch 64, four validation samples, fixed evaluation RNG
- Decoder: rotation increments, tangential COM increments and nonnegative
  rotation-dependent floor clearance; no inference projection

The cohort contains persistent-rest supervision in 2,052/2,192 training and
268/272 validation rollouts. The same-cache frozen trunk baseline is 36.03
degrees mean rotation error and 0.162 m COM RMSE on validation.

## Results

| step | best-of-4 rotation | committed rotation | COM RMSE | penetration | floating | rest speed | spike |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 45.15° | 61.82° | 0.254 m | 0.00% | 0.53% | 0.0070 | 2.57% |
| 2,000 | 43.35° | 59.53° | 0.248 m | 0.00% | 0.46% | 0.0068 | 2.57% |
| 3,000 | **42.92°** | **56.27°** | **0.236 m** | 0.00% | 0.51% | **0.0055** | 3.31% |
| 4,000 | 44.54° | 60.25° | 0.253 m | 0.00% | 0.62% | 0.0068 | 2.94% |
| 5,000 | 45.21° | 63.32° | 0.253 m | 0.00% | 0.78% | 0.0067 | 3.68% |

## Verdict

The representation transfers its intended geometric behaviour: penetration is
zero by construction, floating stays below 0.8%, and every validation episode
has a jointly non-floating/slow sample through step 3,000. Rotation and COM do
not yet beat the deterministic trunk, and validation degrades after step 3,000
despite falling training loss. R1 therefore passes as a physics-safe
initialisation, not as the final model. Step 3,000 is selected transparently by
validation for the support-conditioned stage; this selection is not a sealed
test result.
