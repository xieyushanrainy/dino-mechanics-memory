# Diffusion physics correction probe v1: results

**Date:** 2026-10-09 to 2026-10-10

**Decision:** learned correction did not pass; retain diffusion as a multimodal
trajectory model, but do not claim physically valid rollout generation from the
current parameterisation.

## Scope and integrity

The probe used realistic rigid v3 only: 4,137 training and 208 validation
trajectories. The 12 test UIDs remained sealed. A physics cache added 512
deterministically sampled object-frame points, boundary planes, training-only
contact masks, and persistent-rest masks. Every generated trajectory was
evaluated unchanged. There was no non-penetration projection, stable-face snap,
seated-energy descent, or other completed-path edit.

Distances below are normalised by object radius. A path is invalid if any sampled
surface point penetrates a boundary by more than 0.01 radius. `false floating` is
the fraction of ground-truth contact frames in which the generated object is more
than 0.02 radius from every boundary. `joint coverage` requires at least one
sample in an episode that is non-penetrating, misses no more than 10% of contact
frames, and has rest speed at most 0.02 radius/frame.

## Matched eight-sample results

| arm | best rotation | spike | invalid paths | max penetration | false floating | rest speed | decision |
|---|---:|---:|---:|---:|---:|---:|---|
| P0 existing SE(3) | 32.15° | 4.33% | 91.29% | 0.259 | 25.14% | 0.0109 | baseline |
| mean physics, from scratch | 33.66° | 5.77% | 92.37% | 0.295 | 24.23% | 0.0149 | fail |
| top-5% tail, weight 0.1 | 36.63° | 5.77% | 94.95% | 0.410 | 22.35% | 0.0210 | fail |
| stronger tail coefficient | 35.77° | 6.73% | 90.75% | 0.308 | 29.90% | 0.0173 | fail |
| SE(3) low-LR fine-tune, 1k | 34.69° | 4.81% | 93.51% | 0.305 | 23.14% | 0.0147 | fail |
| rotation-only fine-tune, 5k | 31.26° | 2.40% | 99.58% | 0.356 | 6.19% | 0.0094 | fail |

No learned arm met the registered 50% reductions in both invalid frequency and
penetration depth. The strongest-tail arm reduced invalid frequency by only 0.54
percentage points while making penetration depth, floating, resting speed,
rotation, and spikes worse. Low-learning-rate fine-tuning of the converged SE(3)
checkpoint also moved immediately away from the baseline and was stopped after
2,000 steps; the reproducible 1,000-step checkpoint is reported above.

## What wider sampling establishes

| unchanged SE(3) samples | best rotation | episode has a valid sample |
|---:|---:|---:|
| 8 | 32.15° | 39.90% |
| 32 | 25.51° | 61.54% |
| 128 | 19.43° | 83.65% |

This confirms that the diffusion distribution contains useful rotation and
non-penetrating modes. It does **not** solve physical plausibility. At 128 samples:

- only 1.44% of episodes contain any jointly plausible sample;
- a label-free validity-first/contact-prior selector returns a non-penetrating
  path in 83.65% of episodes, but its false-floating rate is 70.56% and its
  rotation error is 47.67°;
- selecting the valid sample closest to the learned prior improves rotation to
  43.69°, but false floating rises to 83.59%.

The sampler therefore exposes two largely separate modes: intersecting paths that
follow contact, and non-intersecting paths that hover. Ranking cannot recover a
jointly plausible path when the distribution almost never contains one.

## Rotation-only diagnosis

Rotation diffusion was recombined with the trunk's full predicted COM trace. It
had low floating and stable rest speed, but 99.88% of eight-sample paths
penetrated because the fixed COM trace and sampled orientation were geometrically
incompatible. Physics fine-tuning improved rotation to 31.26° and reduced mean
penetration severity, but did not improve validity frequency. Even 128 samples
from the best compromise checkpoint produced a valid path in only 4.33% of
episodes and a jointly plausible path in 0%.

This rules out treating COM and rotation as independently interchangeable
trajectory components. Their contact geometry must be coupled inside the model.

## Why the learned losses failed

1. Mean penetration is diluted across 59 frames, up to six planes, and hundreds
   of surface points. It can fall while rare deep intersections remain.
2. Tail-risk aggregation strengthens the correct failure signal, but when trained
   from scratch it competes with denoising before trajectories have converged.
3. Support attraction and penetration form an unstable trade-off: the model first
   learns to reach boundaries, then frequently passes through them.
4. Fine-tuning a converged model does not fix this representation problem; it
   quickly loses rotation/COM quality without crossing the validity threshold.
5. Fixing COM while diffusing rotation exposes a hard geometric coupling: the COM
   height that is valid for one orientation may penetrate for another.

## Recommended revision

Keep diffusion for multimodality, but change the denoiser's state and conditioning
rather than adding another scalar loss to the current SE(3) increments:

1. encode object support geometry and boundary planes explicitly as tokens;
2. condition on a learned contact-state sequence (free flight, impact, supported),
   trained from contact labels but predicted at inference;
3. denoise coupled pose states relative to the active contact plane, so COM height
   and orientation cannot drift independently;
4. train with contact-balanced batches and a worst-frame signed-distance head;
5. keep broad unchanged sampling, then use validity-first ranking only after joint
   plausible coverage is demonstrated on validation.

The next gate should be joint coverage, not penetration alone: at least 50% of
validation episodes must contain a non-penetrating, contact-consistent, settled
sample before optimizing the selector or final resting-pose accuracy.

## Artifacts

- plan: `docs/DIFFUSION_PHYSICS_CORRECTION_PLAN_V1.md`
- implementation: `experiments/diffusion_rigid_trace_v1/`
- matched and sampling audits: `runs/diffusion_rigid_trace_v1/physics_*.json`
- sealed test used: **false**
