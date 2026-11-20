# E23: the symmetry audit — the floor is genuine, the model's error was inflated

**Date:** 2026-09-30
**Runs:** `runs/kubric_probes/e23_shape_error.json`, `e23b_floor.json`
**Data:** 208 rigid validation episodes; 1,792 episodes / 6,272 pairs for the floor.
**Sealed test:** not used.

---

## The question

Every rotation number in this project is a geodesic between *labelled* point
clouds. Rotate a symmetric object 90° and the shape is indistinguishable while
every labelled point moves — the metric calls that 90° of error. If that happens
at scale, the plateau is partly a floor imposed by the metric, which would explain
why no intervention ever moved it.

This was the largest unaudited assumption in the project.

## Result

| | geodesic | surface-equivalent | change |
|---|---|---|---|
| E8 irreducible floor | 15.4° | **15.4°** | **0.0°** |
| model error (resting window) | 42.0° | **36.4°** | **−5.6°** |
| **recoverable headroom** | **26.6°** | **21.0°** | −5.6° |

**The floor is genuine.** It does not move at all under a symmetry-invariant
metric, so E8's central finding survives the serious alternative explanation.

**The model's error was inflated by 5.6°** — about 13% of the reported number.
Measured against a matched random control (a rotation of the same magnitude about
a random axis), so this is not the metric's saturation: the model's mistakes land
preferentially on poses that leave the shape unchanged.

Aliasing is concentrated rather than uniform:

| episodes reading below the matched control by | share |
|---|---|
| > 5° | 34.6% |
| > 10° | 29.3% |
| > 20° | 18.3% |
| > 40° | **12.0%** |

For roughly one episode in eight the metric is badly wrong.

## Why the floor does not move, and why that is reassuring

The divergence-by-bin table explains itself:

| observation gap | geodesic | surface-equivalent | change |
|---|---|---|---|
| 0.00–0.25 | 15.4° | 15.4° | **+0.0°** |
| 0.25–0.50 | 19.0° | 18.8° | −0.2° |
| 0.50–1.00 | 35.9° | 36.5° | +0.6° |
| 1.00–2.00 | 53.9° | 53.8° | −0.1° |
| 2.00–4.00 | 82.7° | 69.7° | −13.0° |
| 4.00–inf | 106.0° | 81.2° | **−24.8°** |

The correction is **zero at small angles and grows monotonically with angle**,
reaching −24.8° at 106°. That is exactly what symmetry aliasing must look like: a
15° rotation of a symmetric object is not a symmetry, so there is nothing to alias;
a 90° or 180° rotation can be.

So the floor sits in the regime where aliasing cannot occur, and the model's
errors sit in the regime where it can. Both facts follow from one mechanism, which
is why I believe the measurement rather than suspecting the metric.

## What this changes

**Confirmed:** E8's irreducible spread. This was the strongest available
alternative explanation for the plateau and it is refuted. The floor is physical
unpredictability, not a measurement artefact.

**Confirmed:** the diagnosis. 36.4° against a 15.4° floor is still 21° of gap, so
**symmetry does not explain the plateau.** Mean collapse over a multimodal target
stands.

**Restated:** every model error number in this project is inflated by roughly 13%.
The plateau is nearer 36–39° than 43–45° once measured symmetry-invariantly. That
does not change any conclusion, but it should be stated, and a surface-aware
metric should be reported alongside the geodesic from here on.

**New and actionable:** the model is currently *trained* with the geodesic, so it
is being penalised for producing physically equivalent poses. A **surface-based
(symmetry-aware) loss** should recover some of that 5.6°. This is the first
concrete, un-ruled-out improvement in some time. Caveat: 5.6° is what re-measuring
recovers; training against the surface distance has a different gradient structure
and may recover more or less.

## Method note, and four discarded attempts

The audit deliberately does **not** detect symmetry groups. Four attempts at a
detector each failed validation on shapes with known answers:

1. Chamfer distance between a cloud and its rotated copy — an irregular blob
   scored a 35-element group. A densely sampled closed surface lies near itself
   under any rotation, because points slide along it.
2. Radial-profile difference under an absolute threshold, testing rotation orders
   in increasing sequence — blob came back 16-fold, because higher order means
   smaller angle and small rotations always look near-symmetric. It also missed a
   cube entirely: a uniformly sampled cube has isotropic covariance, so its
   principal axes are numerically arbitrary rather than aligned with its faces.
3. Requiring a local minimum in the angular self-difference curve — rejected
   everything, spheres included.
4. Local minimum with a depth criterion plus a continuous branch — 3 of 6
   validation shapes correct.

Approximate symmetry detection from a sampled cloud is a hard geometry problem and
a detector wrong half the time would make the audit worthless. Comparing
**surfaces instead of poses** is symmetry-invariant by construction and needs no
group, which is what the BOP 6D-pose benchmark does.

Two controls make it trustworthy:

* **Per-object calibration.** Surface distance is converted to an equivalent angle
  by rotating each object's own cloud through known angles. Validated: 90° about a
  cube's face axis reads 9°, about a random axis 41°, and on an asymmetric shape
  76°.
* **Matched random control.** Surface distance saturates, so the equivalent angle
  reads below the geodesic even with no symmetry — a real 90° rotation of an
  asymmetric shape measures 76°. Each episode is therefore compared against a
  random rotation of *exactly* its own error magnitude. Without this the entire
  result would have been an artefact of the metric's compression.

Saturation checked directly: 8 of 208 model episodes reach the 180° cap, 0 of 208
controls, and the control median (35.1°) coincides with the geodesic median
(35.1°) — a random rotation reads back at its true angle, so the calibration is
sound.
