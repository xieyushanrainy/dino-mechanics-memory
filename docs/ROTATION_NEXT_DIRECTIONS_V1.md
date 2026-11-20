# Rotation: candidate directions after the ceiling result

## Material passport

- Recorded: 2026-08-31
- Status: **plan only.** Two probes are implemented but deliberately not run.
- Precondition: `ROTATION_CONCLUSIONS_V1.md` — the trunk is within 2% of the
  achievable ceiling for deterministic rotation prediction, and a contact-gated
  angular correction cannot repair the resting pose.
- Sealed test: not to be opened by anything in this document.

Five directions were considered. This records the reasoning for each, ranked by
expected value per unit of cost, and defines the two cheap probes that should
run before any of the expensive ones are committed to.

---

> **SUPERSEDED IN PART, 2026-08-31.** Probes E8, E9 and E10 have since run.
> E9 removes direction 5 (friction would shrink rotations, not make them more
> predictable). E8 weakens direction 2 (the irreducible spread is 18.6 of a 46.8
> deg error, so a generative model addresses at most a quarter of it). E10 shows
> there is no generalisation gap at all, so data volume is not the constraint.
> **UPDATE 2026-09-03 (E11-E13):** capacity is ruled out (4x parameters is
> worse), fitting is governed by passes per episode, and training the full set
> for 10.6 hours dropped training error 11 deg with validation dead flat. The
> bottleneck is **generalisation** — see sections 17-18 of the results document.
> That makes direction 3 (plausibility objective) and more DATA the live levers;
> longer training is closed.

## Ranking

| | direction | value / cost | verdict |
|---|---|---|---|
| 3 | plausibility objective for rigid/trunk | **highest** | do first; no architecture change |
| 2 | diffusion / generative trunk | high ceiling, moderate cost | the right big bet, gated on probe E8 |
| 5 | higher floor friction | sound but expensive | gated on probe E9 |
| 1 | autoregressive rollout | low on its own | only as the sampling structure for 2 |
| 4 | force as an input | likely redundant | verify cheaply, expect little |

---

## The two gating probes

Both are implemented, cheap, and no-training. They answer whether the
unpredictability measured in E6 is **intrinsic to the task** or **a property of
the simulation settings** — the question underneath every direction below.

### E8 — outcome divergence (`probes/e8_outcome_divergence.py`)

*Does a similar observation imply a similar rotation outcome?*

Pairs episodes sharing a UID and environment, so the object and scene are
identical and only the launch condition differs. Measures observation distance
(velocity, angular velocity, boundary gap — standardised) against outcome
divergence (mean geodesic angle between the two ground-truth rotation
trajectories), binned, and split pre- and post-contact.

- Divergence rising from ~0 with observation distance → the mapping is close to
  deterministic; **diffusion buys little** and direction 2 should be dropped.
- Divergence large and flat even in the smallest bin → nearly identical starts
  give different endings; **the target is multimodal** and direction 2 is well
  motivated. The intercept at distance ~0 is the irreducible spread a generative
  model would have to represent, and is the number to quote.

Cross-UID pairs are reported as an upper reference for scale.

### E9 — impact violence stratification (`probes/e9_impact_violence.py`)

*Is rotation more predictable when the impact is gentler?*

Scores each episode's impact violence from ground truth (normal approach speed
at contact, number of separate contact episodes, peak post-contact angular
speed), stratifies into quartiles, and reports per stratum the model's rotation
error, the identity baseline, and **the gap between them**.

The gap is the quantity that matters. Violent impacts produce larger rotations,
which inflates both numbers; only a wider *gap* on gentle impacts means rotation
is genuinely more predictable there.

- Gap clearly wider on gentle impacts → impact chaos is the limiting factor and
  higher friction would plausibly move the E6 ceiling. Justifies direction 5.
- Gap flat across strata → impact violence is not the limit; **higher friction
  would not rescue it**, and a full dataset regeneration is avoided.

---

## Direction 3 — plausibility objective (do this regardless)

The strongest instinct of the five, and the cheapest.

The pattern is already proven in this codebase: V4 deformation does not match
ground-truth deformation, it enforces structural properties — envelope follows
the bounces, compression inward, restoration outward, caps. That produced the
selected result.

E1b says exactly what the rotation analogue should enforce. The model's angular
speed is **flat at 0.4-1.0 deg/frame against a target running 8.0 -> 0.6**. The
*shape* is wrong, not merely the value. Candidate terms:

- angular speed high pre-contact, decaying post-contact (match the profile, not
  the pose);
- resting poses statically supportable — the metric now exists, and 47% of
  resting frames currently fail it;
- temporal continuity of rotation;
- no interpenetration (already present).

Why this escapes the trap E1-E6 measured: **geodesic error rewards hedging**, so
optimising it drives the model to the flat profile. A profile-shape objective
does not — a flat 0.5 deg/frame scores badly against "decays from 8.0 to 0.6"
however safe it is.

**Expect the geodesic number to stay near 48 deg or worsen while trajectories
look markedly better.** Given E6 that is the correct trade, but it must be
stated explicitly in the write-up or it will read as a regression. Report
geodesic as a diagnostic; stop optimising it.

Cost: a loss function. No architecture change, no new data.

---

## Direction 2 — diffusion / generative trunk (gated on E8)

Directly addresses the root cause. A deterministic model under a unimodal loss
must average over possible outcomes; a generative model can commit to one
plausible outcome instead. This is the only direction `ROTATION_CONCLUSIONS_V1.md`
does not close off.

**Design that keeps the cost sane — diffuse the pose, not the point cloud:**

```text
existing trunk (as a conditioning encoder, frozen or fine-tuned)
      |
      v
diffusion head over the pose trajectory
      59 frames x (3 COM + 6D rotation) = 531 dimensions
      |
      v
sample k trajectories -> reconstruct points from pose + reference shape
```

- Model size: a small temporal 1D network, ~1-5M parameters.
- Training cost: comparable per step to the current trunk.
- Sampling: 100 denoising steps x 10 samples at 531 dims is negligible.
- Scope: roughly 400-600 lines. Trunk, loaders and geometry are unchanged.

**The evaluation metric must change or this will look like a failure.** Scored
by mean geodesic error a sample from a good generative model *loses to the
hedge* — that is arithmetic, not a defect. Use best-of-k, coverage, or a
distribution-matching score. Getting this wrong is the most likely way a working
result gets discarded.

**Gate:** run E8 first. If outcomes do not diverge for near-identical
observations, the model will learn a sharp unimodal distribution and reproduce
the hedge at much greater cost.

---

## Direction 5 — higher floor friction (gated on E9)

Physically sound and arguably *more* realistic: more friction means less
sliding, faster settling, less energy in the bounce, so less sensitive
dependence at impact.

The cost is the problem. It invalidates the frozen dataset contract, the sealed
test, every checkpoint, the material gate, the rigid expert and the deformation
bank — a full regeneration and retrain of the whole stack.

**So test the hypothesis on existing data first (E9).** Either result is
publishable as a sensitivity analysis, and a flat result saves the regeneration
entirely.

One caution even if E9 is positive: friction damps the *tangential* response,
but the sensitivity at impact is largely about which corner strikes first and
the resulting normal impulse. Expect friction to reduce the chaos, not remove
it.

---

## Direction 1 — autoregressive rollout (only as part of 2)

The appeal is real: one-step-ahead prediction is much easier, and feeding frames
back would give the model angular state for free.

Two objections, the second fatal on its own:

**Compounding error.** Feeding predictions back accumulates error, worst exactly
where the dynamics are sensitive — immediately after impact.

**It creates no information.** Autoregression reorganises the computation; it
does not add data. At the impact frame the one-step problem is *exactly as hard
as before*: predict post-impact orientation from pre-impact state. It makes 58
steps easier and leaves the one hard step untouched — and a hedge at that step
propagates through everything after it.

Where it does belong: as the **sampling structure for direction 2**. An
autoregressive *stochastic* model commits to one outcome at the impact step
rather than averaging. Autoregression plus a deterministic loss does not help.

The harness already exists —
`experiments/generalisation_stress_test_v1/run_test_autoregressive_rollout.py`
(Experiment C of the stress-test plan) — so measuring the compounding-error
curve is nearly free if the evidence is wanted.

---

## Direction 4 — force as an input (verify, expect little)

Confirmed unused: `trajectory_dataset.MODEL_INPUT_KEYS` carries `x0, x1,
input_mask, reference, dino, dino_valid, dt, gravity, floor_z,
neighbour_indices, neighbour_mask, rest_edge_vectors, rest_edge_lengths`. Only
`gravity` is taken from `metadata["force"]`.

(Note: `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md` section 1 states the
trunk consumes "force information". That is gravity only, and the sentence is
misleading as written.)

Two reasons for pessimism:

- **Largely redundant.** The force is an impulse that launches the object; the
  two observed frames already show its *effect* — linear velocity from
  `x1 - x0`, angular velocity from the Kabsch step rotation, measured with
  essentially zero fit residual on rigid episodes. Adding force means adding the
  cause of something already observed.
- **Wrong regime.** E6 localised all the error post-contact, ~75% of the
  horizon. Launch force says nothing about how the object bounces.

Cheap check before investing: regress the observed step velocity and angular
velocity from the force metadata and inspect R². High R² means redundant, and
the idea can be dropped with evidence rather than intuition.

The one case that would change the answer: if force is applied **continuously
through the rollout** rather than as an initial impulse. Worth confirming from
the generator, since that would make it genuinely new information.

---

## Recommended sequence

1. **Run E8 and E9.** Both no-training, MPS-capable, minutes each. Together they
   decide whether the unpredictability is intrinsic or a simulation artefact,
   which gates directions 2 and 5.
2. **Implement direction 3** regardless of the outcome. It targets the measured
   qualitative failure, reuses a pattern that already worked here, and costs a
   loss function.
3. **Direction 2 if E8 shows divergence**, with a distributional metric agreed
   before any training starts.
4. **Direction 5 only if E9 shows a widening gap**, and budgeted as a dataset
   regeneration rather than an experiment.
5. **Direction 4** as a ten-minute redundancy check whenever convenient.

### Commands (hold until instructed)

```bash
conda activate mpm-dino-poc
export PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1

# E8 - outcome divergence (ground truth only, no model)
python -m experiments.rotation_rigid_prior_twopass_v1.probes.e8_outcome_divergence \
  --dataset new_datasets --manifest data/manifests/rigid_multiboundary_v2.json \
  --output runs/probes_rotation_v1/e8_outcome_divergence.json \
  --split validation --family rigid

# E9 - impact violence stratification (one forward pass of the frozen baseline)
python -m experiments.rotation_rigid_prior_twopass_v1.probes.e9_impact_violence \
  --dataset new_datasets --manifest data/manifests/rigid_multiboundary_v2.json \
  --config config/rigid_multiboundary_v2.json \
  --checkpoint runs/probes_rotation_v1/baseline_best_migrated.pt \
  --output runs/probes_rotation_v1/e9_impact_violence.json --device mps
```

Both are implemented and syntax-checked. **Neither has been executed**, and no
result from either is recorded anywhere in this repository.
