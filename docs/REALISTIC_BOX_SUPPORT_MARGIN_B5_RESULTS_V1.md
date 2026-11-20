# Realistic box B5: learned support margin

## Question

Can the diffusion proposal learn to avoid marginal resting faces where the
gravity line is near or outside a small support polygon?

## Method

Starting from B4 step 500, add a differentiable support-function loss to the
null-plan half of diffusion training.  For 16 directions in the supporting
plane, the loss computes a soft extremal contact point and requires the
COM-centred support patch to extend at least 0.02 object radii in every
direction.  It is applied only on persistent ground-truth rest frames.

The null-plan restriction is important: that first pass proposes the terminal
rotation from which deployable inference chooses a discrete support face.  The
conditioned second pass has already fixed that face through the native support
chart, so a face-quality penalty there cannot teach face selection.

Training used B4's rest-motion weights, support weight 2.0, learning rate 1e-6,
and 1,000 updates.  No output projection or oracle inference is used.

## Result

| box metric | B1e | B4 anti-slide | B5 support loss |
|---|---:|---:|---:|
| selected rest speed | 0.01386 | 0.00846 | **0.00708** |
| selected weak support | 33.65% | 32.69% | **29.81%** |
| mean support margin | -0.09895r | -0.10082r | **-0.10151r** |
| best-of-16 rotation | **37.09 deg** | 36.95 deg | 37.32 deg |
| selected rotation | **68.45 deg** | 69.35 deg | 72.03 deg |
| invalid / floating | 0% / 0% | 0% / 0% | **0% / 0%** |
| selected spike | 8.65% | 9.62% | **7.69%** |
| consensus approved | 98.08% | 100% | **100%** |

`weak support` means the proxy-hull COM depth is under 0.02r or the selected
face area is under 5% of the object's largest candidate face.

The training diagnostic moved in the intended direction: the null proposal's
mean differentiable margin rose from 0.0113r over the first 500 updates to
0.0191r over the second 500.  However, the fraction on the wrong side of zero
changed only from 43.88% to 42.95%.  Continuous rotation gradients improve
nearby margins but inefficiently cross the discrete boundary between support
faces.

## Hard-gate control

As a control, B4 candidates were required at inference to have depth >= 0.02r
and relative face area >= 0.05 before entering consensus.

| box metric | B4 ordinary | B4 hard support gate |
|---|---:|---:|
| weak support | 32.69% | **2.88%** |
| selected rotation | 69.35 deg | 77.42 deg |
| rest speed | **0.00846** | 0.01022 |
| spike | **9.62%** | 22.12% |
| consensus approved | **100%** | 89.42% |

This confirms that the support metric identifies the visual symptom, but hard
rejection is too blunt and removes candidates that preserve trajectory quality.

## Decision and revised architecture

Do not promote B5 or the hard gate.  Keep B4 as the anti-slide candidate.  The
next support experiment should make support face identity an explicit sampled
variable alongside rest onset, then jointly diffuse the within-face heading,
rotation path, and tangential COM path.  Give every candidate face dense-hull
features (COM depth, area, normal, height) and train the face/contact-plan head
with both the observed target face and a bounded plausibility preference.  This
lets the model move probability between discrete faces instead of asking a
continuous SO(3) loss to cross a face-selection Voronoi boundary.

Before that training, replace the order-preserving 512-point physics proxy with
a hull/extreme-point set.  The prior GLB audit already showed that the current
proxy can miss visible mesh extrema; the same error can falsely certify support
as well as penetration.  Final metrics must use dense render geometry even if
the denoiser continues to consume a compact point set.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/B5_support_margin_step1000.pt`
- `runs/realistic_box_support_diffusion_v1/B5_support_margin_step1000_support_eval.json`
- `runs/realistic_box_support_diffusion_v1/B4_rest_motion_support_audit_eval.json`
- `runs/realistic_box_support_diffusion_v1/B4_rest_motion_support_gate_eval.json`
