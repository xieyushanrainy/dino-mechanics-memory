# Contact-conditioned diffusion probe v1

**Date:** 2026-10-10

## Question

Can explicit boundary tokens, a sampled contact schedule, and a contact-relative
clearance coordinate make the diffusion distribution contain trajectories that
are jointly non-penetrating, contact-consistent, and settled?

## Fixed scope

- Dataset: realistic rigid v3, 4,137 train / 208 validation trajectories.
- The 12 test UIDs remain sealed.
- Inputs remain the first two frames.
- No completed-path projection, stable-face snap, or seated-energy descent.
- Geometry uses the existing 512-point reference shape and up to six planes.
- All initial decisions use seed 42; repeat seeds are justified only after a gate
  is crossed.

## Ordered experiments and gates

### C1 — contact labels and global contact diffusion

Derive a seven-state sequence per frame: free flight plus one state for each of
six padded plane slots. A plane is active when its ground-truth minimum signed
point distance is at most 0.02 object radii; the closest active plane supplies
the single-plane label. Train a small continuous one-hot diffusion model from the
existing pooled trunk condition.

Report committed and best-of-8 contact F1, first-contact timing error, active-plane
accuracy, and sample diversity. Continue if best-of-8 contact F1 is at least 0.70
and first-contact error is at most five frames.

### C2 — boundary-token cross-attention

Encode every valid plane separately from its normal, point relative to observed
COM, and mask. Add frame-to-plane cross-attention to the contact denoiser. Use the
same seed, schedule, width, and training budget as C1.

Continue with the better contact planner. Boundary attention is supported if it
improves best-of-8 contact F1 by at least 0.03 or plane accuracy by at least 0.05
without worsening first-contact error.

### C3 — oracle-contact pose diffusion

Condition a six-channel SE(3) residual diffusion model on the ground-truth contact
sequence and explicit boundary tokens. This tests the pose architecture separately
from contact-plan prediction.

Gate on eight unchanged samples:

- best rotation no worse than 34.15 degrees;
- spike rate below 5%;
- invalid-path fraction below 70%;
- joint plausible episode coverage at least 30%.

Failure here means predicted contact cannot help; revise the pose representation
before joint training.

### C4 — one-active-plane clearance coordinates

Add a generated clearance channel. On oracle-contact frames, reconstruct the COM
normal coordinate from sampled rotation, the active plane, object support height,
and nonnegative generated clearance. Tangential COM remains generated. This is a
generative coordinate chart, not post-hoc correction.

Primary evaluation is the single-active-plane subset. Continue only if:

- invalid-path fraction falls by at least 50% versus C3;
- joint plausible coverage reaches at least 50%;
- rotation and spike gates remain satisfied.

### C5 — predicted-contact and multi-plane extension

Run only if C2 and C4 pass. Replace oracle contact with sampled C2 schedules, then
extend clearance reconstruction to two simultaneous active planes. Compare oracle
and predicted-contact results to isolate contact-planning error.

## Interpretation

- Lower training distance loss without path-level validity is surrogate failure.
- Oracle-contact failure is a representation failure, not a planner failure.
- Oracle success plus predicted-contact failure isolates contact timing/identity.
- Single-plane success plus multi-plane failure isolates the corner-contact solve.
- Broad sampling is useful only when joint plausible coverage rises; penetration-
  only coverage is not a success.
