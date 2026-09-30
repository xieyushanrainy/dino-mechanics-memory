# Extending the rigid path to object-object collision: effort analysis

**Date:** 2026-09-30
**Question:** what would it take to handle objects colliding with each other,
rather than only with static planes?
**Short answer:** the geometry is a few days. The **circular dependency** is what
costs weeks, and there is a cheap diagnostic that should be run before committing
to either.

---

## 1. What the current design assumes

Two assumptions are load-bearing, and only the first is obvious.

**Obstacles are infinite static planes.** `GenericBoundaryGraph` (135 lines) builds
a point-to-plane graph: signed distance is a dot product, the normal is given, and
top-*k* runs over M = 6 planes. `boundary_velocity` exists in the contract but is
zero in every current dataset.

**The batch element is one rigid body.** This is the deeper one.
`centered_reference`, `canonical_targets` and `ballistic_com` each compute **one**
centre, **one** radius and **one** rotation per batch element by masked-mean over
all N points. Single-object is baked into the *target geometry*, not just the
obstacle representation.

Boundary data touches **30 files** across `src/` and `experiments/` (~7,300 lines),
including the deterministic non-penetration projection that currently delivers
0.000 penetrating frames, the stable-pose projection, and 15 probe/eval scripts.

---

## 2. The real cost is circular, not geometric

To know where object B is at frame *t*, you must predict B's trajectory. But B's
trajectory depends on A. So one object cannot be predicted in isolation — and our
model predicts whole horizons in a single pass precisely because autoregressive
rollout was measured to be worse for long-horizon coherence.

Three ways out, with an order-of-magnitude spread in cost:

| | what the obstacle is | circular? | deployable? |
|---|---|---|---|
| **A. Frozen obstacles** | other objects at their observed frame-1 pose | no | yes |
| **B. Oracle obstacles** | other objects' ground-truth trajectories | no | **no** — diagnostic only |
| **C. Joint prediction** | all K objects predicted together | resolved | yes |

### Measured: how good is the frozen approximation?

Across 181 colliding objects:

- median first contact at **frame 3 of 24**; 54% make contact within the first four frames
- by contact time the other object has moved a median of **0.72 of its own radius** from its observed pose
- **27%** have moved less than 0.25 radii — frozen is a fair approximation
- **41%** have moved more than 1.0 radii — frozen is plainly wrong

So freezing is defensible for roughly a quarter of collisions and clearly wrong for
two fifths. It is not a free win, but it is also not obviously useless — and it is
the only non-circular option that is honest about what two frames can tell you.

---

## 3. Effort, by path

### Path A — frozen obstacles · **~1 week**

Keeps the single-object target geometry entirely intact. Only the obstacle
representation changes.

- **New `PointCloudObstacleGraph`** mirroring `GenericBoundaryGraph`'s output
  contract (`point_message`, `global_message`, `signed_distance`,
  `selected_weight`), so every downstream consumer is unchanged. Distance becomes
  point-to-nearest-surface-point instead of point-to-plane; the dataset supplies
  per-point `surface_normals`, so the normal is available. At ~194 points per
  object and 6 objects, brute force is ~4.5M distances per scene — fine. *2–3 days.*
- **Data loader** for the Kubric subset: ragged objects, asset-level splits, a
  synthesised floor plane, rotation targets taken from the quaternions rather than
  Kabsch. *2–3 days.*
- **Config changes:** `frames` 59 → 24, `dt`, and the key-horizon list
  (`1, 8, 16, 30, 40, 59`). *half a day.*
- **Non-penetration:** `_project` resolves planes simultaneously in closed form.
  Against a frozen point cloud this still works — push along the nearest contact
  normal — but it is no longer exact, and the guarantee of 0.000 penetrating frames
  will not hold. *1 day, plus accepting a weaker guarantee.*

### Path B — oracle obstacles · **~3 days on top of A**

Identical to A but the obstacle cloud is read from ground truth at every frame.
Not deployable. Its value is as an **upper bound**: it separates "the model cannot
handle collisions" from "the model cannot predict where the other objects went."
Without that separation, a poor result from Path A or C is uninterpretable.

### Path C — joint prediction · **4–6 weeks, and it is a rewrite**

What PhysiFormer does (their block pattern alternates spatial → temporal →
**object** → temporal attention). The batch element becomes a *scene*.

- **Target geometry** must become per-object: `centered_reference`,
  `canonical_targets`, `ballistic_com` all need an object-index argument and ragged
  masking. Every one currently returns one value per batch element. *1 week.*
- **Losses and metrics** become per-object-within-scene with masking. Note the trap
  we already hit once: a normalised weighted mean silently cancels a constant
  weight, so per-object weighting must scale the total, not ride inside the mean.
  *3–4 days.*
- **Cross-object attention** in the trunk, plus object-id embeddings and ragged
  padding to the largest object in the batch. *1 week.*
- **The deterministic safeguards**, which are the parts that currently *work*:
  non-penetration between two moving bodies is a simultaneous projection, not a
  closed-form push; and `support_polygon.py` assumes the support surface is the
  floor — an object resting *on another object* has its support polygon defined by
  that contact. *1–2 weeks.*
- **Every probe and evaluation script** that indexes one object per episode. *1 week.*

---

## 4. Recommendation

**Run Path B first, as a measurement, before committing to anything.** Roughly a
week and a half including the loader, and it answers the question that decides
whether Path C is worth 4–6 weeks: *with perfect knowledge of where the other
objects go, how much does rotation error improve?*

- **Large improvement** → collisions are a real signal the current model is blind
  to, and Path C is justified.
- **Little improvement** → the other objects were never the limiting factor, Path C
  would be weeks spent on a non-problem, and Path A's frozen approximation is
  sufficient for whatever is left.

This is the same shape as every useful step in this project: E6's contact oracle
cost nothing and ruled out a whole direction; E8's ground-truth measurement
redirected the entire investigation; the jitter null turned an uninterpretable
number into a result.

**One caveat that should temper the whole exercise.** The gap analysis
(`KUBRIC_DATASET_GAP_ANALYSIS_V1.md`) found that this dataset does **not** address
the bottleneck we diagnosed — it has *fewer* repeats per conditioning than ours (7
vs 16), so it does not fix the calibration failure, and the 16.9° irreducible
spread is a property of physics rather than of our data. What it does offer is
**9.4× the object diversity**, which treats the generalisation gap E13 found.

Object-object collision is therefore a **scope extension**, not a fix for the
plateau. Worth doing if the goal is a more capable model on a richer dataset; not
worth doing if the goal is to move the 43–45° number.
