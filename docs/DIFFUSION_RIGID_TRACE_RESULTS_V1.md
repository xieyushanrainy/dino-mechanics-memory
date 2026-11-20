# Conditional diffusion for rigid traces — five-hour probe

**Date:** 2026-10-09

**Branch:** `diffusion-rigid-trace-v1`

**Sealed test used:** no

## Verdict

The probe supports continuing with conditional diffusion, but not replacing the
deterministic predictor yet.

- On **single-object Kubric**, joint SE(3) diffusion reaches **56.70° best-of-8**
  and **0.447 m committed COM RMSE**, versus the frozen trunk's 64.24° and
  0.699 m. Its 111.28° sample spread is very large, but it still beats a matched
  random-scatter control (about 74.27° at that spread). The samples therefore
  contain learned conditional structure rather than only an order-statistics gain.
- On the complete non-test **realistic rigid v3** population, rotation-only
  diffusion reaches **36.62° best-of-8** at the pre-registered 30k endpoint.
  Joint SE(3) reaches **38.92°** at 30k. A reproducible, post-hoc selected 20k
  SE(3) checkpoint reaches **32.08°**, with a 2.40% temporal-spike rate.
- The generative model is useful for **coverage**, not yet for a single committed
  forecast. On realistic v3, the same-cache trunk is 40.28° / 0.180 m, whereas
  the post-hoc 20k SE(3) run's first sample is 58.37° / 0.241 m. Best-of-8 should
  not be presented as deployable point-prediction accuracy.

## What was trained

Both arms condition a temporal convolutional DDIM model on the frozen trunk's
pooled physical features. Rather than generate absolute poses, they generate the
residual **incremental** motion relative to the trunk trajectory:

- rotation arm: one SO(3) log-vector increment per future frame;
- SE(3) arm: the rotation increment plus COM displacement, normalised by object
  radius, per future frame.

Reconstruction composes rotations and COM displacements from the final observed
frame. This is a rigid trace, not independent point generation. Rotation is about
the instantaneous COM coordinate frame; rotation about a contact point is still
representable because the coupled COM translation supplies the corresponding
orbital motion.

Kubric required a separate cache/data path because its exact simulator quaternion
targets, object-level asset split, masks, and 16-frame horizon differ from the
realistic dataset interface.

## Data and protocol

| dataset | train trajectories | validation trajectories | split guard |
|---|---:|---:|---|
| Kubric single object | 4,289 | 1,193 | disjoint assets; 1,017 test trajectories untouched |
| realistic rigid v3 | 4,137 | 208 | 259/13 train/validation UIDs; 12 test UIDs untouched |

All reported diffusion metrics use eight deterministic (`eta=0`) DDIM samples,
50 denoising steps, seed 42 for training, and a separate fixed evaluation RNG.
The RNG separation matters: earlier exploratory files without the `rngfixed`
suffix are invalid because intermediate evaluation changed subsequent training.

## Results

### Pre-registered 30k endpoints

| dataset / arm | best-of-8 rotation | first-sample rotation | COM RMSE | spread | spike rate |
|---|---:|---:|---:|---:|---:|
| Kubric rotation | 59.30° | 91.35° | — | 107.78° | 11.23% |
| Kubric SE(3) | **56.70°** | 88.52° | **0.447 m** | 111.28° | 11.57% |
| realistic rotation | **36.62°** | 73.28° | — | 99.87° | **2.88%** |
| realistic SE(3) | 38.92° | 75.34° | 0.267 m | 99.09° | 8.17% |

Exact same-cache frozen-trunk references are 64.24° / 0.699 m on Kubric and
40.28° / 0.180 m on realistic v3. These references make the distinction clear:
Kubric SE(3) improves both coverage and COM; realistic diffusion improves
best-of-8 rotation coverage but worsens the committed estimate.

### Realistic SE(3) early stopping (post hoc)

The original run's 20k checkpoint was best. Repeating a run with an exact 20k
endpoint reproduced it within 0.02°:

| selection | best-of-8 | first sample | COM RMSE | spread | spike rate |
|---|---:|---:|---:|---:|---:|
| original curve at 20k | 32.0646° | 58.3131° | 0.2411 m | 74.28° | 2.40% |
| independent 20k endpoint | **32.0822°** | 58.3735° | 0.2414 m | 74.40° | 2.40% |

This is a robust exploratory finding, but it is **post-hoc model selection** and
must remain labelled as such until early stopping is specified before another run.

## Kubric matched-spread null

For every validation trajectory, the null takes the frozen trunk pose, applies
eight independent random fixed-magnitude SO(3) perturbations, and keeps the lucky
minimum. This prices the min-of-eight advantage without learned conditioning.

| random jitter | resulting spread | null best-of-8 |
|---:|---:|---:|
| 60° | 78.57° | 62.33° |
| 75° | 97.07° | 68.33° |
| 90° | 114.73° | 75.71° |
| 105° | 125.06° | 84.16° |

Linear interpolation on the rising branch gives approximately **72.80°** at the
rotation arm's 107.78° spread and **74.27°** at the SE(3) arm's 111.28° spread.
Their margins are therefore about **13.50°** and **17.57°**, respectively. This
reverses the overly pessimistic reading based on the old truncated null curve,
which ended near 79° spread.

## Interpretation and next experiment

The user's diagnosis is supported: with only two observed frames, the future is
multimodal enough that a conditional distribution is a more appropriate target
than a single squared-error trajectory. The strongest evidence is not simply that
best-of-8 falls; it is that Kubric diffusion clears a same-cache, matched-spread
random control by a wide margin, and realistic SE(3)'s selected result reproduces.

The present model is nevertheless under-calibrated and unstable across training:
its spread is often 99–111°, checkpoint quality is non-monotonic, and the first
sample is substantially worse than the deterministic trunk. The next bounded
experiment should therefore keep the incremental SE(3) representation but add:

1. a pre-specified validation early-stop rule (evaluate every 5k, select by
   best-of-8 plus a committed-error guard);
2. classifier-free guidance or residual-strength interpolation toward the trunk,
   swept on validation, to recover point quality while retaining mode coverage;
3. per-episode calibration against repeated-rollout outcome spread, rather than
   rewarding unconditional sample breadth.

Do not open the sealed test until those choices and thresholds are frozen.

## Reproduction

The implementation is in `experiments/diffusion_rigid_trace_v1/`. Unit tests
cover SO(3) round trips, SE(3) trajectory round trips, and contact-pivot
representability. The trustworthy result files are:

- `runs/diffusion_rigid_trace_v1/kubric_rotation_full_rngfixed.json`
- `runs/diffusion_rigid_trace_v1/kubric_se3_full_rngfixed.json`
- `runs/diffusion_rigid_trace_v1/kubric_matched_null_extended.json`
- `runs/diffusion_rigid_trace_v1/realistic_rotation_full.json`
- `runs/diffusion_rigid_trace_v1/realistic_se3_full.json`
- `runs/diffusion_rigid_trace_v1/realistic_se3_posthoc20k.json`
