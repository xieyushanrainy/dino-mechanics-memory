# Contact-conditioned diffusion probe v1: results

**Date:** 2026-10-10  
**Dataset:** realistic rigid v3, 4,137 train / 208 validation episodes  
**Test policy:** the 12 test UIDs remained sealed  
**Execution:** local Apple MPS; every individual run completed in under one hour

## Outcome

The probe establishes that contact-relative clearance is a useful generative
coordinate, while contact timing/identity prediction remains the bottleneck.
Oracle single- and multi-plane clearance models pass the pose and physics gates.
Replacing oracle contacts with committed sampled contacts degrades coverage,
especially at corners.

No completed trajectory was projected, snapped, or optimized. The model samples
clearance variables and a decoder maps pose plus those variables into a contact-
relative coordinate chart. The multi-plane decoder solves the simultaneous
linear coordinate map once per frame; it does not modify a completed rollout by
energy descent.

## Dataset audit

- Contact occupies 82.1% of train frames and 82.5% of validation frames.
- Plane slot 1 (the floor) supplies 193,320 of 200,371 labelled train-contact
  frames. The other planes are extremely imbalanced.
- Only 5.7% of train frames and 7.4% of validation frames touch multiple planes.
- Validation contains 165 single-plane and 43 multi-plane episodes.
- The dominant contacted plane is slot 1 in 4,011/4,137 training episodes.

These statistics make binary contact F1 easy and corner identity difficult, so
plane accuracy and corner recall are reported separately.

## Sequential results

| Stage | Key result | Decision |
|---|---:|---|
| C1 global contact diffusion | best-of-8 F1 0.919; timing MAE 2.38 frames; plane accuracy 0.771 | pass |
| C2 boundary cross-attention, 2.5k | best F1 0.923; timing 2.39; plane accuracy 0.862 | supported at early stop |
| C2 continued to 10k | plane accuracy collapsed to 0.649 while diffusion loss fell | do not select by diffusion loss |
| C3 oracle-contact SE(3), warm start | best checkpoint rotation 34.67 degrees, but about 98% invalid and 0% joint coverage | fail: contact tokens alone do not couple COM and rotation geometrically |
| C4 contact-frame-only clearance | 66.2% single-plane invalid; 40.6% coverage | fail: free frames can still cross the plane |
| C4 all-frame clearance, joint fine-tune | best physical checkpoint 19.1% single-plane invalid; 87.9% coverage, but rotation 38.8 degrees | geometry pass, pose regression |
| C4 split clearance head, frozen pose | rotation 30.52 degrees; spike 1.44%; 16.5% invalid; 81.8% single-plane coverage | full pass |
| C5 committed single-state contacts | 21.5% single-plane invalid; 66.7% coverage; overall 60.6% | useful degradation, still viable |
| C5 oracle multi-plane clearance, 5k | rotation 32.27 degrees; spike 3.85%; overall coverage 85.6% | pass |
| C5 committed multi-label contacts | multi-label F1 0.321; corner recall 0.206; overall coverage 47.1% | fail at planner |

All coverage values are best-of-8 episode coverage under the joint requirement:
non-penetrating path, false-floating rate at most 10%, and normalized rest speed
at most 0.02. Invalid-path fraction averages over the eight samples.

## What each experiment says

### C1/C2 — the distribution contains usable contact plans

C1 passes its preregistered best-of-8 gate, but the gap between committed and
best-of-8 results is material: final committed F1 is 0.745 and plane accuracy is
0.554. Boundary attention improves best plane accuracy to 0.862 at 2.5k, but the
gain is unstable. A zero-gated attention rerun has only 0.464 best plane accuracy
at the same budget. Boundary tokens are informative, but the present MSE
diffusion objective does not reliably preserve their identity signal.

### C3 — explicit oracle contact is not enough

The warm-started denoiser begins exactly equal to the existing SE(3) denoiser;
new contact and boundary paths are zero-gated. Even with oracle timing and plane
identity, invalidity remains about 98% and joint coverage is zero. Therefore the
failure is not caused only by the contact planner. A token can state that contact
should occur without enforcing the rotation-dependent support distance required
between COM and the plane.

### C4 — clearance coordinates supply the missing coupling

Constraining only labelled contact frames leaves a loophole: sampled free-flight
frames can penetrate before or after contact. Generating nonnegative clearance
against the episode's active plane for every frame closes that loophole.

Jointly fine-tuning all pose channels achieves strong physics but damages rotation.
The successful factorization freezes the validated six-channel SE(3) diffusion
and trains a small clearance diffusion head. That head receives noisy pose,
contact timing/identity, global condition, and boundary tokens. Its sampled
clearance is combined with sampled rotation and object support height to decode
the COM normal coordinate. Thus COM, rotation, contact identity, timing, and
boundary geometry meet in the generated state without overwriting pose quality.

The final C4 model reaches:

- 30.52 degrees best-of-8 rotation;
- 1.44% spike rate;
- 16.5% single-plane invalid samples;
- 81.8% single-plane joint plausible episode coverage;
- 77.9% overall joint coverage.

### C5 — corners are learnable with oracle contacts, but not yet predictable

The six-clearance head generates one clearance per selected plane and decodes COM
using their simultaneous coordinate constraints. At the selected 5k checkpoint,
oracle multi-contact conditioning gives 85.6% overall joint coverage. Subtracting
the 165 single-plane episodes shows approximately 72.1% coverage on the 43
multi-plane episodes, with about 50.0% invalid samples.

The multi-label contact planner does not recover the rare corner signal. Its own
committed corner recall is 0.044 (best-of-8 only 0.114). In the end-to-end run,
global committed corner recall is 0.206, overall coverage falls to 47.1%, and
inferred multi-plane episode coverage is only 16.3%. This isolates the remaining
bottleneck to rare-event contact planning rather than the pose/clearance decoder.

## Selected artifacts

- `runs/contact_conditioned_diffusion_v1/C1_global_contact.pt`
- `runs/contact_conditioned_diffusion_v1/C2_boundary_attention_earlystop.pt`
- `runs/contact_conditioned_diffusion_v1/C4d_split_clearance_frozen_pose.pt`
- `runs/contact_conditioned_diffusion_v1/C5_predicted_contact.json`
- `runs/contact_conditioned_diffusion_v1/C5_multi_plane_clearance_earlystop.pt`
- `runs/contact_conditioned_diffusion_v1/C5_multilabel_contact.pt`
- `runs/contact_conditioned_diffusion_v1/C5_predicted_multicontact.json`

## Recommendation

Keep the frozen-pose split-clearance architecture. Do not jointly fine-tune the
pose denoiser yet. The next experiment should target the planner with explicit
rare-event treatment: oversample multi-plane transition windows, predict contact
events/durations before dense frame labels, use per-plane class-balanced or focal
loss, and validate committed corner recall rather than best-of-N binary F1. Only
after committed corner recall improves should the planner and clearance head be
jointly fine-tuned with a small learning rate and physics-based early stopping.
