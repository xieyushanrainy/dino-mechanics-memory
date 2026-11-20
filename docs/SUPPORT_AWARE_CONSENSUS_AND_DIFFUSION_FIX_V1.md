# Support-aware consensus and the proper diffusion fix

## Decision

A support-aware consensus score is the cheapest deployable improvement.  It uses
only object geometry and sampled trajectories available at inference, requires
no oracle future, and does not alter a trajectory after generation.  It should
be implemented as a **soft preference**, not a hard rejection rule.

It is not the complete learned solution.  The proper solution is to make the
discrete support face part of the diffusion state and jointly learn face choice,
rest timing, rotation, and tangential motion.

## Why the selector change is cheaper

The current sampler already produces 16 candidates and enumerates the stable
hull face associated with every candidate.  Each face already has:

- signed COM depth inside its support polygon (`-margin`; larger is safer);
- face area relative to the object's largest hull face;
- face normal and height;
- predicted rest timing and existing motion/contact scores.

Therefore support quality can be added to selection without retraining or
changing the denoiser.  Runtime overhead is negligible compared with diffusion
sampling.

Area alone is insufficient.  A large but narrow face, or a face whose edge lies
under the COM, can still be marginal.  The primary quantity must be COM depth
inside the support polygon; relative face area is a secondary robustness cue.

## Recommended consensus score

Preserve the existing validity constraints first:

1. reject penetration or an infeasible boundary chart;
2. require a predicted persistent rest event for ordinary approval;
3. retain the existing tail-speed, angular-motion, floating, and spike score.

Among the remaining candidates, form a bounded support badness:

```text
depth_quality = percentile_rank(COM support depth)       # high is good
area_quality  = percentile_rank(relative support area)   # high is good
support_badness = 0.7 * (1 - depth_quality)
                + 0.3 * (1 - area_quality)

selection_score = existing_physics_score
                + lambda_support * support_badness
```

Candidate-relative percentile ranks avoid dependence on object scale and keep
the additional term in `[0, 1]`.  Sweep `lambda_support` over
`{0.01, 0.025, 0.05, 0.1}` on validation.  Select the largest value that reduces
weak support without materially degrading rotation, rest speed, spike rate, or
consensus coverage.

Do not use a strict minimum-area/depth gate as the default.  The B5 control
reduced weak box support from 32.69% to 2.88%, but selected rotation degraded
from 69.35 to 77.42 degrees, spike rose from 9.62% to 22.12%, and consensus
approval fell from 100% to 89.42%.  This demonstrates that support is a ranking
preference, not an isolated binary validity test at the current sample count.

## Limitation of the cheap fix

Consensus can only choose among generated candidates.  If all 16 samples choose
the same narrow or marginal face, rescoring cannot create a broad-face future.
It can also trade observation compatibility for generic stability if the
support term is too strong.  These are selection limitations, not tuning bugs.

The present 512-point proxy is another limitation.  It was selected by point
order rather than geometric extremity, and the dense-GLB audit found visible
extrema that it misses.  Support-aware selection should use a hull/extreme-point
physics set, and final reporting should use dense GLB geometry.

## Proper diffusion fix

### Representation

For every object, enumerate candidate support faces from its dense convex hull.
Represent each face with:

- body-frame outward normal;
- signed COM depth inside the face polygon;
- relative face area and minimum in-plane extent;
- COM height in that resting configuration;
- an availability mask for variable candidate counts.

Extend the diffusion state with a support/contact plan:

```text
support-face identity + rest onset + contact activity
+ SO(3) increments + tangential COM increments + boundary clearance
```

Face identity is discrete and should be diffused categorically (or with a
straight-through/Gumbel relaxation during the first implementation).  It must
not continue to be inferred only as the face nearest a continuous terminal
rotation.

### Denoising architecture

At every denoising step:

1. estimate the clean support plan and SE(3) trajectory;
2. construct the selected face token from dense-hull features;
3. transform extreme/contact points with the clean rotation estimate;
4. recompute plane gaps and support margins;
5. feed face, gap, margin, rest timing, and motion messages back through boundary
   cross-attention;
6. jointly update face logits, rotation, tangential motion, and clearance.

This keeps support identity coupled to the trajectory instead of predicting a
face beside an independent motion path.

### Training losses

Use staged ablations, adding one term at a time:

1. ordinary clean-trajectory diffusion and face-plan denoising loss;
2. B4 tangential rest-velocity and accumulated-drift losses;
3. bounded COM-inside-support margin loss on predicted clean rest frames;
4. rotation-dependent dense penetration and floating losses;
5. consistency between selected face, rest onset, terminal rotation, and the
   contact patch induced by the predicted trajectory.

Ground-truth face labels supervise the plan during training, but inference must
sample the plan from observations.  The final evaluation must use inferred rest
timing and face identity only.

### Deployment

Sample joint face/trajectory hypotheses, apply hard boundary validity checks,
then use the soft support-aware consensus score above.  Consensus remains useful
as a production validity/ranking layer even after face diffusion is trained; it
is not a substitute for teaching the generator to cover good support modes.

## Promotion gates

Compare against B1e and B4 using the same validation seeds and sample count.
Promote only if all of the following hold:

- weak-support rate decreases materially under dense geometry;
- rest speed retains B4's improvement;
- penetration and floating do not regress;
- selected rotation changes by less than 1 degree, unless a larger trade is
  explicitly accepted;
- spike rate changes by less than 2 percentage points;
- consensus coverage remains at least 98%;
- improvements repeat across at least three sampling seeds.

The sealed test split remains untouched until the architecture and selector
weight are fixed.

## Existing evidence

- B4 shows that diffusion-native rest losses reduce sliding by about 39% without
  projection.
- B5 shows that a continuous support-margin loss moves support quality in the
  right direction, but cannot efficiently change discrete face identity.
- The B5 hard-gate control shows that support geometry is diagnostically useful,
  while strict rejection is too expensive in trajectory quality.

See `REALISTIC_BOX_REST_MOTION_B4_RESULTS_V1.md` and
`REALISTIC_BOX_SUPPORT_MARGIN_B5_RESULTS_V1.md` for the measurements.

