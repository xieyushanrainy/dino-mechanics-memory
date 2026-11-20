# Kubric support-mode diffusion probe v1

**Date:** 2026-10-12  
**Budget:** six-hour iterative local-MPS/lab probe  
**Sealed test:** must remain unused

## Goal

Teach the diffusion trajectory model to enter a physically supportable resting
basin without external projection or seated energy descent, while preserving the
selected K5b boundary result: zero penetration, low floating, and the pretrained
rotation distribution.

The important distinction is between transient point/edge contact and a claimed
resting state.  A corner impact can be physical.  A near-stationary tail supported
only by a point or edge, with the COM projection outside a non-degenerate support
polygon, is not.

## Fixed baseline

K5b combines the frozen Kubric SE(3) rotation stream with K2 tangential motion and
native nonnegative clearance.  Across four seeds it gives 0% penetration,
3.53--3.68% floating, 92.37--92.88% best-of-eight joint coverage, 56.41--57.30
degrees best-of-eight rotation, and about 0.007 radius/frame rest speed.  Its two
streams do not condition on one another.

## Metrics and gates

Add exact support-polygon evaluation on episodes that actually settle:

- unstable resting-frame fraction (positive support margin or degenerate contact
  hull);
- episode-level terminal instability;
- support margin in object radii;
- point/edge-supported resting fraction;
- committed and best-of-N rotation, penetration, floating, rest speed and angular
  speed.

Any selected model must retain zero penetration, floating no worse than 5%, and
best-of-eight rotation no worse than the K5b range by more than 2 degrees.  A
support branch is useful only if it materially lowers committed terminal
instability; improvements obtained only through an oracle are reported as a
representation ceiling, not an inference result.

## Sequential approaches

### S0 — support audit

Measure ground truth, K2, and K5b under the same exact support-polygon metric.
Audit the number of truly settled Kubric episodes and nearest stable-face coverage.
This distinguishes wrong support from the short-horizon/non-rest population.

### S1 — oracle support-conditioned joint diffusion

For settled training episodes, enumerate stable convex-hull support faces and label
the candidate nearest the ground-truth terminal body-up direction.  Add the chosen
support normal, a settles flag, and rest onset to the diffusion condition.  Start
from K2, oversample settled episodes, and jointly denoise rotation, tangential
motion and clearance.  Native clearance decoding remains unchanged.

This is the representation gate.  If oracle support conditioning cannot lower
instability without losing rotation/boundary quality, predicted support cannot help.

### S2 — guarded coupling from K5b

If S1 demonstrates support headroom, retain the frozen base rotation generator and
K2 clearance generator, then train zero-initialized cross-stream/residual blocks on
their provisional clean trajectories.  Only final/adaptor parameters are trainable
initially.  The refiner must jointly see rotation, tangential motion, clearance and
support state at every denoising step.

### S3 — predicted support plan

Train a class-balanced support-mode head over each object's enumerated stable faces,
including a `not-settled-within-horizon` state.  Validate committed face accuracy and
terminal stability, not only best-of-N coverage.  Only then replace oracle support
conditioning and optionally unfreeze the final pose blocks at a small learning rate.

## Stop and re-plan rules

- Stop an approach after two scored checkpoints without joint improvement.
- Do not trade penetration for support stability; native clearance remains fixed.
- Do not force rest on episodes whose ground truth has no rest onset in the horizon.
- Do not select checkpoints by diffusion loss alone.
- Commit code and document findings after every completed approach, including
  negative results.

