# B0 boundary-chart feasibility audit

## Material Passport

- Origin Skill: academic-research-suite experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-10-13
- Verification Status: VERIFIED ON TRAIN/VALIDATION CACHE
- Sealed Test Used: no

## Result

The axis-aligned convex-boundary chart passes its structural gate. It represents
an unordered floor/wall/box plane set, recomputes rotation-dependent object
support bounds at every frame, and natively decodes COM inside the feasible
region. It is not a correction applied to a completed trajectory.

The existing cache provides 4,137 training episodes (2,069 box, 2,068 floor)
and 208 validation episodes (104 each). Multi-plane contact occupies 5.67% of
training frames and 7.40% of validation frames; 704 training and 43 validation
episodes contain at least one edge/corner-contact frame. This is imbalanced but
large enough for stratified training.

On target-token round trips, every decoded frame is geometrically feasible and
the minimum normalized signed gap is positive. The overall mean COM
reconstruction error is 0.00822 m on training and 0.00278 m on validation. That
error is inherited from the selected floor model's clipped one-sided clearance
latent during high free flight; bounded box axes and in-range floor clearances
round-trip to numerical tolerance.

The same target tokens were decoded against boxes scaled to 0.8x and 1.25x.
This counterfactual test has no trajectory ground truth, but verifies the key
geometry claim: the decoder uses the supplied plane offsets rather than the
training box dimensions and produces non-penetrating paths whenever the rotated
object fits the resized box.

## Decision

Proceed to B1. Warm-start the selected realistic floor denoiser, add a
permutation-invariant plane-set context, and fine-tune on paired floor/box data.
Select on path-level box validity/contact/rest and a floor-regression guard, not
diffusion loss alone.

Artifacts:

- `runs/realistic_box_support_diffusion_v1/B0_chart_audit.json`
- `experiments/realistic_box_support_diffusion_v1/core.py`
- `tests/test_realistic_box_support_diffusion.py`
