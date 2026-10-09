# Diffusion physics correction probe v1

**Date:** 2026-10-09

**Constraint:** no deterministic non-penetration projection and no seated-energy
descent. Every reported path must be emitted directly by the learned sampler or
selected unchanged from its samples.

## Question

Can conditional SE(3) diffusion generate boundary-valid trajectories and plausible
resting tails without sacrificing its distributional rotation coverage?

## Dataset

Realistic rigid v3 only for the five-hour probe: 4,137 train / 208 validation
trajectories, with the 12 test UIDs sealed. Unlike the 16-frame Kubric horizon,
roughly 79% of these trajectories reach a measurable rest state.

## Arms, in order

1. **P0 — oversampling audit:** draw 32 unchanged samples from the existing 20k
   SE(3) checkpoint. Measure raw validity and whether physics-only rejection or
   ranking can recover a useful sample.
2. **P1 — learned boundary loss:** train the same architecture with physical
   auxiliaries evaluated on its denoised clean-trajectory estimate:
   penetration on all frames; support gap only where truth is in contact; COM
   velocity and terminal drift only where truth is persistently at rest.
3. **P1 sweep:** short matched runs over physical-loss weight. Select using a
   registered validation score, not rotation alone.
4. **P2 — guided DDIM:** only if P1 does not produce enough valid samples, take
   gradients of the same boundary/rest energy during the final DDIM steps. This
   changes sampling but never edits a completed path.

No arm uses exact stable-face snapping: earlier experiments found real resting
poses average 8.82 degrees away from the nearest face. No generic static-stability
loss is included in the first sweep because its prior six configurations recovered
only 0.8–1.8 degrees of about 58 degrees available.

## Metrics and gates

All physical distances are normalised by object radius.

| measure | gate |
|---|---:|
| sample paths with penetration deeper than 0.01 radius | reduce by at least 50% vs P0 |
| mean maximum penetration | reduce by at least 50% vs P0 |
| false floating on true contact/rest frames | no worse than P0 |
| terminal COM speed on true rest frames | no worse than P0 |
| best-of-8 rotation | degrade by at most 2 degrees from 32.08 degrees |
| temporal rotation spike rate | remain below 5% |
| sealed test use | exactly zero |

The primary gate is the joint physical-validity plus rotation gate. A lower
penetration loss alone is not success if samples float, freeze, or lose their
distributional coverage.

## Interpretation rules

- If P0 already has a substantial valid fraction, unchanged-sample rejection is
  preferred over changing the model, but its selected rotation score must be
  reported without oracle access.
- If P1 passes, boundary physics is learnable in this generative formulation even
  though earlier point-predictor settled losses were null.
- If P1 improves loss values without crossing physical metrics, it repeats the
  historical surrogate failure and is negative.
- P2 is successful only if guided paths remain temporally smooth; lowering
  penetration by creating late trajectory jumps is a failure.
