# Net-wrench boundary-aware diffusion results v1

**Date:** 2026-10-11  
**Status:** completed iterative probe; K5b selected for boundary plausibility  
**Dataset:** realistic rigid v3, 4,137 train / 208 validation  
**Sealed test:** not used

## Material Passport

- Verification Status: **VERIFIED**
- Evidence: fixed validation metrics and deterministic checkpoint re-evaluation
- Data boundary: realistic and Kubric train/validation only; sealed tests unused
- Inference boundary: no projection, guidance, energy descent, rejection, or
  oracle sample selection

## N0 — compact representation audit

The 18-channel net-wrench recurrence is expressive: validation reconstruction
error is 2.47e-7 radii for COM and 0.082 degrees for rotation. It removes the
per-plane allocation ambiguity and closest-point discontinuity of the preceding
54-channel experiment.

## N1 — oracle-contact epsilon diffusion

N1 used dynamic boundary cross-attention, late-weighted trajectory supervision,
zero-gap attraction for active planes, inactive penetration repulsion, inward
velocity loss, and rest force/torque losses. Inference was ordinary DDIM without
projection or guidance.

| Step | Best rotation | COM RMSE | Invalid | Floating | Spike | Joint success |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 98.64 deg | 3.26 radii | 99.64% | 51.40% | 100.0% | 0% |
| 1,000 | 102.26 deg | 3.44 radii | 99.76% | 46.42% | 99.52% | 0% |

The denoising loss fell from 2.65 to 1.37 and floating improved, but nearly every
trajectory penetrated a boundary. The model learned coarse translation while
small net-wrench errors accumulated into invalid paths. N1 was stopped after two
checkpoints without joint improvement.

**Decision:** reject N1 and run the preregistered N2 clean-wrench (`x0`)
prediction branch. Predicted contact remains gated off.

## N2 — oracle-contact clean-wrench diffusion

Changing only the prediction target from epsilon to clean normalized wrench
substantially improved learnability:

| Step | Best rotation | COM RMSE | Invalid | Floating | Rest speed | Rest angular | Joint success |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 93.67 deg | 0.376 radii | 99.52% | 39.08% | 0.028 | 24.17 deg/frame | 0% |
| 1,000 | 87.20 deg | 0.319 radii | 100.0% | 37.83% | 0.024 | 20.68 deg/frame | 0% |

Contact F1 reached 0.873, so the model learned oracle-correlated contact timing and
coarse dynamics. It nevertheless failed boundary validity. A fixed committed-
sample audit found sustained, deep penetration: 60.86% of valid frames were below
-0.01 radii, median minimum gap was -0.086 radii, and the 5th percentile was
-0.779 radii. This is not a threshold artefact.

**Decision:** reject N2 and test N3 by resuming its checkpoint with an asymmetric,
boundary-dominant signed-distance and contact-normal-velocity objective. N3 must
improve penetration and floating jointly; predicted contact remains gated off.

## N3 — asymmetric boundary-dominant continuation

N3 resumed N2 with a 0.01-radius margin, 5x active-side penetration cost,
contact-normal-velocity loss, 10x overall physics weight, and a lower learning
rate. It found the expected but unacceptable opposite extreme:

| Continuation step | Best rotation | Invalid | Floating | Spike | Rest speed | Joint success |
|---:|---:|---:|---:|---:|---:|---:|
| 250 | 103.87 deg | 96.39% | 79.33% | 32.69% | 0.034 | 0% |
| 500 | 91.17 deg | **65.87%** | 91.74% | 24.52% | 0.021 | 0% |

N3 crossed the invalidity gate by moving objects away from oracle-active planes;
it did not learn seated contact. This demonstrates the floating/penetration
tradeoff directly and rejects scalar penalty escalation as the solution.

**Decision:** reject N3. N4 will address diffusion-timestep exposure: x0 physics
losses will be applied at all noisy timesteps rather than only the cleaner half,
using a symmetric zero-gap target and moderate weights.

## N4 — all-timestep boundary supervision

N4 resumed N2 with physics losses on all diffusion timesteps, zero target
clearance, moderate 2x active penetration asymmetry and 5x physics weight.

| Continuation step | Best rotation | COM RMSE | Invalid | Floating | Spike | Rest speed | Joint success |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 94.75 deg | 0.330 | 93.63% | 71.41% | 44.23% | 0.018 | 0% |
| 500 | **83.78 deg** | **0.298** | 96.63% | 49.39% | 20.19% | 0.019 | 0% |

All-timestep x0 supervision improved rotation, COM, spikes and rest, but did not
produce boundary-valid paths. Global body wrench remains insufficiently tied to
the active plane even when oracle identity enters cross-attention.

**Decision:** reject N4. The next structural test is a learned plane allocator.
It must first reconstruct plausible trajectories from oracle net wrench; only a
passing allocator may be inserted into diffusion.

## N5 — learned plane allocator oracle-wrench gate

The allocator received ground-truth net force/torque, oracle-active planes and
current recurrent geometry. It parameterized nonnegative normal plus tangential
plane impulse; angular change used `r(q) x J` plus a penalized learned contact
correction. Only allocated wrench drove contacted frames.

| Step | COM RMSE | Rotation | Invalid | Floating | Rest angular |
|---:|---:|---:|---:|---:|---:|
| 500 | 1.56 radii | 87.99 deg | 97.12% | 29.79% | 164.74 deg/frame |
| 1,000 | 1.18 radii | 86.79 deg | 99.52% | **14.97%** | 247.71 deg/frame |

N5 learned to place objects near active planes, but could not reconstruct the
known body wrench or stable rotation. It fails the pre-diffusion decoder gate;
putting it inside diffusion would confound allocator and generator errors.

**Decision:** reject N5 without diffusion training. Use single-object Kubric as
a control for whether the observed failure is realistic-data-specific.

## K0/K1 — single-object Kubric control (K1 retracted)

A Kubric-specific cache adapter added exact floor geometry, 512 persistent
surface samples, and contact/rest labels to 4,289 train and 1,193 validation
trajectories. K0 compact recurrence reconstruction passed at 4.35e-7 radii COM
and 0.082 degrees rotation.

K1 trained x0 net-wrench diffusion with the Kubric temporal backbone and
all-timestep boundary supervision:

| Step | Best rotation | COM RMSE | Invalid | Floating | Spike | Joint success |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 73.55 deg | 1.53 | 78.58% | 74.16% | 1.42% | 0% |
| 1,000 | **66.68 deg** | 1.19 | 80.22% | 79.13% | 0.67% | 0% |
| 1,500 | 68.57 deg | **0.933** | 93.42% | **45.40%** | 0.34% | 0% |

**Retraction:** K1 used the legacy cache's future COM, which averaged all 2,048
padded target slots, while observed COM, radius and surface geometry used active
points. The mismatch was 1.22 radii in an audited example. K1's optimization
numbers are retained above for provenance but do not support a boundary-learning
conclusion.

**Decision:** reject K1. K2 will generate nonnegative floor clearance as a
native diffusion coordinate together with rotation and tangential motion. This
is a decoder parameterization, not inference-time pose correction.

## K0b/K2 — corrected Kubric clearance-coordinate diffusion

The cache adapter was corrected to compute future COM over active target points.
K0b then reconstructed COM to 6.57e-8 radii and rotation to 0.082 degrees. A
clearance-coordinate decoder that clamps penetrative labels to a safe chart
reconstructed COM within 0.047 radii and rotation to 0.082 degrees.

K2 diffused rotation increments, tangential COM increments and a softplus
clearance latent. Rotation-dependent object support determines normal COM height
inside the decoder; there is no post-hoc projection, guidance or rejection.

| Step | Best rotation | COM RMSE | Invalid | Floating | Joint success | Rest speed | Rest angular |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 64.42 deg | 1.44 | **0%** | 3.53% | 90.53% | 0.0077 | 0.52 deg/frame |
| 2,500 | **63.20 deg** | **1.41** | **0%** | **3.76%** | **91.45%** | **0.0060** | **0.33 deg/frame** |
| 3,000 | 63.86 deg | 1.48 | **0%** | 4.87% | 90.78% | 0.0070 | 0.39 deg/frame |

K2 is the first learned diffusion result in this probe to solve penetration and
floating jointly. It passes the physical-plausibility gate decisively, but not
the full trajectory gate (rotation <=45 degrees and lower tangential COM error).

**Decision:** preserve K2 as a successful boundary-aware model and fine-tune a
K3 branch for rotation/tangential accuracy. Structural nonpenetration remains
fixed by the generative coordinate chart.

## K3 — trajectory-weighted clearance fine-tuning

K3 resumed K2 with 5x trajectory supervision and 2x rotation weight. Its best
1,500-step checkpoint retained 0% penetration, 6.75% floating and 90.03% joint
coverage while improving COM to 1.32 radii. Rotation changed only from 63.20 to
62.57 degrees, showing that loss weight was not the orientation bottleneck.

**Decision:** retain K2/K3 motion streams, but prevent contact training from
overwriting the stronger original rotation generator.

## K4/K4b — frozen SE(3) motion plus clearance adapter

K4 froze the original 30k-step Kubric SE(3) diffusion model and trained a
separate one-channel x0 clearance model. This exactly preserved the original
56.67-degree best-of-8 rotation while obtaining 0% penetration, 14.49% floating
and 94.89% joint coverage at 2,000 steps. COM error was 3.19 radii because the
frozen model uses legacy padded COM coordinates.

K4b tested deterministic conversion from padded absolute COM using observed
active-point fraction. It did not help (3.20 radii COM; rest speed 0.021) and is
rejected. The mismatch is not a scalar occupancy rescaling.

## K5/K5b — hybrid frozen rotation and learned motion/clearance

The final hybrid uses frozen original SE(3) diffusion for rotation and the
clearance-coordinate model for tangential motion and clearance. The streams are
combined before native coordinate decoding; no pose is projected afterward.

| Motion/clearance stream | Best rotation | COM RMSE | Invalid | Floating | Joint coverage | Rest speed |
|---|---:|---:|---:|---:|---:|---:|
| K3 step 1,500 | 56.67 deg | **1.33** | **0%** | 6.59% | 91.37% | 0.0067 |
| K2 step 2,500 | 56.67 deg | 1.42 | **0%** | **3.68%** | **92.54%** | 0.0069 |

K5b is the selected physical model because it gives the strongest boundary/rest
result while preserving the original diffusion model's rotation distribution.
It solves the stated penetration/floating/rest objective on single-object
Kubric, but does not solve committed orientation accuracy (88.54 degrees) or the
original full-trajectory rotation gate.

### Seed robustness

Full 1,193-episode validation was repeated with sampling seeds 7, 99 and 2026 in
addition to 1042. Across the four seeds, penetration was always 0%, floating was
3.53--3.68%, joint coverage 92.37--92.88%, best-of-8 rotation 56.41--57.30
degrees, COM RMSE 1.406--1.424 radii, and rest speed 0.0068--0.0072. The selected
physical result is therefore not a favorable-seed artefact.

## K6 — independent tangential adapter

K6 froze rotation and clearance and trained a separate two-channel x0 tangential
adapter on corrected active-point COM. Validation RMSE worsened as training loss
fell: 1.55 at 1,000 steps, 1.70 at 2,000, 1.88 at 3,000, and 1.68 at 4,000.
The adapter overfits and is rejected. K2's joint tangential/clearance stream
remains selected.

## Main conclusion

Penalty-only boundary learning failed repeatedly on realistic and Kubric data,
even with oracle contact and dynamic geometry. The deciding factor was making
signed clearance a native generative coordinate whose decoder jointly uses
predicted rotation and object support. This removes the unstable need for a
global learned wrench to discover an exact boundary manifold. A separate motion
stream then prevents contact learning from degrading multimodal rotation.

## Artifacts

- `runs/net_wrench_diffusion_v1/N0_audit.json`
- `runs/net_wrench_diffusion_v1/N1_epsilon_oracle_2500.json`
- `runs/net_wrench_diffusion_v1/N1_epsilon_oracle_2500_step1000.pt`
- `runs/net_wrench_diffusion_v1/N2_x0_oracle_2500_step1000.pt`
- `runs/net_wrench_diffusion_v1/N2_x0_oracle_gap_diagnostic.json`
- `runs/net_wrench_diffusion_v1/N3_x0_boundary_1000_step500.pt`
- `runs/net_wrench_diffusion_v1/N4_x0_all_steps_750_step500.pt`
- `runs/net_wrench_diffusion_v1/N5_allocator_3000_step1000.pt`
- `runs/net_wrench_diffusion_v1/kubric_physics_cache.pt`
- `runs/net_wrench_diffusion_v1/K0_kubric_audit.json`
- `runs/net_wrench_diffusion_v1/K1_kubric_x0_2500_step1500.pt`
- `runs/net_wrench_diffusion_v1/K0b_kubric_active_com_audit.json`
- `runs/kubric_clearance_diffusion_v1/K2_clearance_3000.json`
- `runs/kubric_clearance_diffusion_v1/K2_clearance_3000_step2500.pt`
- `runs/kubric_clearance_diffusion_v1/K3_trajectory_finetune_2000_step1500.pt`
- `runs/kubric_clearance_diffusion_v1/K4_frozen_motion_adapter_3000_step2000.pt`
- `runs/kubric_clearance_diffusion_v1/K5_hybrid_rotation_clearance.json`
- `runs/kubric_clearance_diffusion_v1/K5b_hybrid_k2motion.json`
- `runs/kubric_clearance_diffusion_v1/K5b_hybrid_k2motion_reproduction.json`
- `runs/kubric_clearance_diffusion_v1/K5b_seed7.json`
- `runs/kubric_clearance_diffusion_v1/K5b_seed99.json`
- `runs/kubric_clearance_diffusion_v1/K5b_seed2026.json`
- `runs/kubric_clearance_diffusion_v1/K6_tangent_adapter_5000_step4000.pt`
