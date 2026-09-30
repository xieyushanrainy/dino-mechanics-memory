# Kubric MOVi-C dataset: can it train the rigid path?

**Date:** 2026-09-30
**Dataset:** `new_datasets/kubric_data/dino_train` — 1,000 scenes, 3.5 GB
**Verdict:** usable, but only after two real changes. One gap is blocking for 68%
of the data, and the dataset does **not** address the failure our analysis
identified as most important.

---

## 1. What it contains

| | Kubric MOVi-C | ours (`rigid_multiboundary_v2`) |
|---|---|---|
| scenes / episodes | 1,000 | 1,584 train + 208 validation |
| objects per scene | **3–10** (mean 6.3) | 1 |
| object trajectories | **6,499** | 1,584 |
| distinct assets | **929** | 99 train objects |
| instances per asset | 7 (median) | 16 rollouts per object |
| points per object | **194 median**, 85–1,362 | 2,048 |
| frames | 24 | 59 |
| timestep | **0.084 s (11.9 fps)** | 0.033 s (30 fps) |
| horizon | 2.02 s | 1.97 s |
| ground-truth rotation | **exact quaternions** | derived via weighted Kabsch |
| DINO | precomputed, 384-d, dinov2-small, 12 isolated views | precomputed, 384-d |
| surface graph | 8 neighbours, prebuilt, 0% cross-object edges | 8 neighbours |
| colliders | none stored (floor at z≈0) | 6 explicit planes |
| visibility | **32% of points visible at frame 0** | full |

Verified directly: the point clouds are rigid to **9.5 × 10⁻⁷ m** of pairwise
distance drift, so Kabsch-style rotation recovery is valid; the prebuilt graph
contains no edges between objects; and all 2,048 points belong to objects — there
are no static background points to filter.

---

## 2. What it gives us that our dataset does not

**Exact rotation targets.** `object_quaternions_wxyz [T,K,4]` is the simulator's
own pose. Our entire target pipeline derives rotation from point clouds by
weighted Kabsch, which puts an SVD in the loop and was the subject of a whole
line of investigation (R1). Here the target is given.

**Far more rotation to learn from.** Mean total rotation per object is **102°**,
median 102.7°, and **98% of objects rotate more than 30°**. Rotation in the second
half of the horizon averages 66°, so the motion is sustained rather than
front-loaded.

**9.4× the object diversity** — 929 distinct Google Scanned Objects assets against
our 99 training objects.

**Multi-object interaction**, if we want it: a real collision setting rather than
a single body against static planes.

---

## 3. The gaps, in order of severity

### 3.1 Multi-object collisions — blocking for 68% of the data

Our rigid path predicts **one object against static planar boundaries**. Measured
across 321 object trajectories:

- **14.8%** of frames are in object-object contact (within 10% of the object's own radius)
- **only 32.1%** of objects never touch another object
- **43.6%** are in contact for more than 10% of their frames

Restricting to collision-free objects leaves roughly **2,060 usable trajectories**
— about **1.3×** our current 1,584. That is not a material increase, and it
discards 4 of every 5 hours of simulation in the dataset.

Using all 6,499 requires extending the boundary graph from static planes to
**moving obstacles**: other objects' positions and velocities become part of the
conditioning, and they are themselves only partially observed. That is an
architecture change, not a data-loading change.

### 3.2 Ten times fewer points per object

Median **194 points** per collision-free object, against our 2,048. This is the
gap I would most expect to be underestimated: every contact measurement in our
analysis — support polygons, hull margins, non-penetration, contact-band
detection — assumed a dense cloud. A convex hull of the contact set is a very
different object at 194 points, and `support_polygon.py`'s `MIN_EXTENT` guard was
calibrated on 2,048.

The model pads to 2,048, so it will *run*; the question is whether contact
geometry survives the sparsity. Worth measuring before committing.

### 3.3 Time resolution is 2.5× coarser

dt = 0.084 s against our 0.0333 s. At 11.9 fps a bounce is resolved by roughly one
frame. Our entire diagnosis concerned **post-contact** rotation, and while E6
showed that knowing contact *timing* precisely is worth only 0.9°, resolving the
contact event at all requires frames. 24 frames also means `config.model.frames`
and the time embedding need changing, and every horizon-indexed metric
(`key_horizons = 1, 8, 16, 30, 40, 59`) needs redefining.

### 3.4 No collider metadata

Only a floor, inferred at z ≈ 0 (minimum z over all frames: 0.008). Our pipeline
expects explicit `boundary_point / boundary_normal / boundary_velocity /
boundary_mask`, and MOVi-C has no walls. We would lose the multiboundary
evaluation structure entirely — the floor/single/edge/corner panels that E14 used,
and the `box` environment that half our episodes use.

### 3.5 No splits, manifest, or sealed test

`dino_train` is a flat directory; there are no validation or test siblings. Our
pipeline is driven by a frozen manifest with object-level splits and a sealed
test that has been protected throughout this project. A new manifest with
**asset-level** splits would need building — and since the same asset appears in
a median of 7 scenes, splitting by scene rather than by asset would leak objects
across the boundary.

### 3.6 Occlusion, and which DINO to use

Only **32% of points are visible at frame 0**. Positions in `coords_world` come
from the simulator and are complete, so `x0`/`x1` are unaffected. But the dataset
offers two feature sets: `dino_visible` (realistic, sparse) and `dino_isolated`
(12 rendered views per object, ~87% coverage, 1,774 of 2,048 points valid).
`dino_isolated` is the closer match to our current setup and the practical choice;
`dino_visible` would be a harder and more honest benchmark.

---

## 4. Does it address the bottleneck we diagnosed?

**Partly — and not the part that matters most.** Being specific, because this is
what decides whether the work is worth doing.

**It does not reduce the multimodality.** The 16.9° irreducible spread is a
property of the physics (unobserved friction, restitution, contact geometry), not
of our dataset. Kubric has the same property; PhysiFormer's own notes attribute
their multimodality to the same cause.

**It does not fix the calibration failure.** E19/E20 traced that to each
conditioning being observed once, so a model can learn the *marginal* spread but
never the *conditional* one. Kubric has a **median of 7 instances per asset**
against our 16 rollouts per object — fewer repeats, not more. Each instance still
has a unique initial condition. This is the same structural limitation.

**It does address the generalisation gap.** E13 found that once the model actually
fits its training data, a gap appears and widens — and E11 showed capacity is not
the constraint. A gap that appears on fitting is the one failure mode more data
genuinely treats, and **9.4× the object diversity** is the right medicine for it.

So the two datasets trade off in opposite directions:

| | ours | Kubric |
|---|---|---|
| repeats per conditioning | 16 | 7 |
| distinct objects | 99 | 929 |
| helps with | conditional uncertainty | generalisation to unseen objects |

---

## 5. Recommendation

**Worth doing, scoped narrowly, and for the generalisation gap specifically —
not as a fix for the plateau.**

Three steps, cheapest first:

1. **Measure before building.** Sample the ~2,060 collision-free trajectories and
   check two things: does the contact geometry survive at 194 points, and what
   does E8's pairing measurement give on this dataset? If Kubric's irreducible
   spread is also ~17°, that independently replicates our central finding on a
   different simulator — which is worth more to the write-up than any training
   run.

2. **Build a loader for the collision-free subset**, with asset-level splits and a
   sealed test held back from the start. Use `dino_isolated`, synthesise a single
   floor plane, and take rotation targets from the quaternions rather than Kabsch.
   Expect to change `frames`, `dt` and the key-horizon list.

3. **Only then** consider extending the boundary graph to moving objects, which
   unlocks the other 4,400 trajectories. That is the expensive path and should be
   gated on step 1 showing the data is worth it.

**What I would not do:** treat this as a way past the 43–45° plateau. The plateau
is an objective problem, and this is a data intervention. It may lower the number
by improving generalisation to unseen objects — that would be a real result — but
the mechanism we identified is untouched.
