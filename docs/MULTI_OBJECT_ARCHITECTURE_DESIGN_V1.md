# Multi-object collision: architecture design and effort

**Date:** 2026-09-30
**Goal:** a more capable model on richer data — objects colliding with each other,
not just with static planes. Redesign permitted.
**Headline:** the boundary graph generalises from *planes* to *implicit surfaces*
with almost no structural change, and our existing **two-pass design already
resolves the circular dependency**. This is a ~3 week extension, not the 4–6 week
rewrite I estimated before reading the literature.

---

## 1. What the literature says, and which parts apply

Four systems matter here. Two are validated on **MoVi-C — our exact dataset**.

**SDF-Sim** (DeepMind, NeurIPS 2024). Represents each object by a *learned signed
distance function* — an 8×128 MLP per asset, pretrained and then frozen — and
queries those SDFs to find collisions. The payoff is structural: SDF-based
inter-object edges give a **linear** rather than quadratic number of collision
edges. On MoVi-C: 33% fewer graph edges, 42.8% less peak memory, 43% faster than
mesh-based. Scales to hundreds of objects and 1.1M nodes.

**FIGNet** (DeepMind, ICLR 2023). Replaces node-based collision edges with
**face-face hyper-edges**, reporting ~4× accuracy and ~8× efficiency over
node-based methods. Its stated motivation is the exact risk in our situation:
node-based collision detection **misses collisions on sparse meshes**, and we have
a median of 194 points per object.

**PhysiFormer** (Oxford, 2026). Handles object interaction with **no collision
geometry at all** — full attention across every scene vertex per frame, with
factorised spatial/temporal/object axes and 16 register tokens. Elegant, and the
wrong choice for us: it needs 100,000+ trajectories, and E11 measured that 4× our
capacity made things *worse*.

**Sparse contact blocks** (MeshTransolver line, 2026). Proximity search →
thickness-aware filtering → top-*k* sparsification, injected *before* global
propagation, with later refinement restricted to the structural mesh.

### The useful realisation

That last description is **what `GenericBoundaryGraph` already does.** It computes
signed distances, filters by a proximity sigmoid (`cutoff_fraction`,
`temperature`), takes top-*k*, and injects the messages before the pose heads. Our
contact design is already the shape the field converged on. What is wrong is only
the *obstacle representation*: infinite static planes.

---

## 2. The design

### 2.1 Generalise the obstacle from plane to implicit surface

A plane **is** an SDF: `distance = (p − q) · n`, with gradient `n`. Our boundary
graph consumes exactly four quantities per (point, obstacle) pair:

```
signed distance · surface normal · relative normal velocity · tangential velocity
```

An object SDF supplies all four: the distance from a query, the normal from its
gradient, and the velocities from the obstacle object's own predicted motion. So
`GenericBoundaryGraph`'s **feature layout, top-k sparsification, proximity
weighting and output contract are unchanged**. Only the distance function is
swapped.

The obstacle set becomes `{floor plane} ∪ {SDFs of the other K−1 objects}`.
Top-*k* over that set is linear in object count — SDF-Sim's argument, arriving for
free in our existing code.

**Fitting the SDFs.** We have no GSO meshes locally, but `coords_local` +
`surface_normals` give an oriented point cloud per asset, which is the standard
input for fitting an implicit surface. 929 assets, each an 8×128 MLP, pretrained
once and frozen — SDF-Sim's recipe exactly.

*Why SDF over FIGNet's faces:* faces would require downloading and aligning the
GSO meshes, and `source_face` indexes the original mesh rather than our 2,048
points. SDFs need only what the dataset already contains. FIGNet's sparse-mesh
warning still applies and is answered the same way — an SDF is a continuous
surface, so it cannot miss a collision between sampled points the way
node-to-node distance can.

### 2.2 The circular dependency is already solved

To place object B at frame *t* you must predict B, which depends on A. Our current
model has this problem **for boundaries already**, and the A2 repair solves it:

```
trunk features
  → provisional pose (supervised)
  → boundary graph evaluated AT that provisional pose
  → final pose
```

Generalise one word — pose → *poses*:

```
trunk features
  → provisional poses for ALL K objects
  → inter-object contact graph evaluated at those provisional poses
  → final poses for all K objects
```

No autoregression, one forward pass, whole horizon. This matters: both
ObjectForesight and our own Stage 5 found whole-horizon prediction better than
autoregressive for long-horizon coherence, and the two-pass structure is already
built, trained and tested.

A third pass is the natural refinement if two proves insufficient — cheap to try,
since the machinery is identical.

### 2.3 What must actually become per-object

The unavoidable rewrite, and it is bounded. `centered_reference`,
`canonical_targets` and `ballistic_com` each currently return **one** centre,
radius and rotation per batch element, via masked-mean over all N points. Each
needs an object-index argument and ragged masking.

Rotation targets come from the dataset's **quaternions** rather than Kabsch, which
removes an SVD from the target path entirely.

### 2.4 What stays exactly as it is

- The trunk, the rigid-prior tokens, the time embedding, the DINO pathway (384-d,
  matching `dinov2-small`).
- Top-*k* contact sparsification and proximity weighting.
- **The discrete K-way mixture head.** Stage 5 measured this beating the
  generative head (30.34 vs 33.03), and E15/E16/E17 established why. Do not
  replace it.
- **The deterministic safeguards as refinement.** Six configurations failed to
  learn stability; projection works.

---

## 3. Effort

| # | Work | Estimate |
|---|---|---|
| 1 | Fit and freeze 929 per-asset SDFs from oriented point clouds; verify against sampled points | 3 days |
| 2 | `ImplicitObstacleGraph` — swap the distance function, preserve the output contract | 3 days |
| 3 | Kubric loader: ragged objects, asset-level splits, sealed test, quaternion targets, floor synthesis | 4 days |
| 4 | Per-object target geometry (`centered_reference`, `canonical_targets`, `ballistic_com`) | 4 days |
| 5 | Two-pass generalisation to K objects; per-object losses with masking | 4 days |
| 6 | Non-penetration between moving bodies; support polygon against a non-floor surface | 5 days |
| 7 | Metrics, probes, evaluation for per-object reporting | 4 days |
| | **Total** | **~5.5 weeks, or ~3 weeks for a first trainable version (1–5)** |

Items 6 and 7 can follow a first training run. Item 6 is the one I would expect to
overrun: resolving interpenetration between two *moving* bodies is a simultaneous
projection rather than the closed-form push that currently guarantees 0.000
penetrating frames, and `support_polygon.py` assumes the support surface is the
floor — an object resting *on another object* needs its support polygon defined by
that contact.

### Two traps worth naming in advance

**Per-object loss weighting.** We already hit this once: a normalised weighted mean
silently cancels a constant weight, so per-object weighting must scale the total,
not ride inside the mean. It will reappear here.

**Sparse-mesh collision misses.** FIGNet's whole motivation. At 194 points per
object, verify the SDF contact graph detects collisions the point clouds alone
would miss — and test it explicitly rather than assuming.

---

## 4. Recommended sequence

**Week 0 — the cheap measurement first.** Before writing the model, run the oracle
obstacle experiment: feed ground-truth other-object trajectories as moving
obstacles into the *current* architecture. It needs only items 2 and 3 in
degraded form, and it answers whether collisions are a signal the model is blind
to, or a small correction. E6's contact oracle cost nothing and closed a whole
direction; this is the same move.

**Weeks 1–3 — items 1–5.** A trainable multi-object model, evaluated per object.

**Weeks 4–5 — items 6–7.** The safeguards and full evaluation.

**Keep the K-way mixture and the sealed-test discipline throughout.** They are the
two things in this project that have consistently held up.

## 5. What this will and will not achieve

**Will:** a genuinely more capable model — 6,499 object trajectories instead of
1,584, 929 assets instead of 99, real collision dynamics, and exact rotation
targets. That is a substantially stronger system and a better thesis contribution
than the single-object model.

**Will not:** move the 43–45° plateau by itself. That is the conditional-mean
problem, and it is a property of the objective. Kubric has *fewer* repeats per
conditioning than our dataset (7 vs 16), so the calibration failure is untouched,
and the ~17° irreducible spread is physics rather than a dataset artefact.

The gain to expect is on the **generalisation gap** E13 found — the one failure
mode that more object diversity genuinely treats. Worth stating as the hypothesis
up front, so the result can be measured against it rather than rationalised after.
