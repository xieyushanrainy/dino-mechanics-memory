# Experiment plan v2 — staged, resumable

**Date:** 2026-09-10
**Supersedes:** the R1-then-R2b sequencing in `ARCHITECTURE_REVAMP_V1.md` §3

---

## Where the evidence stands

| # | Established | Source |
|---|---|---|
| 1 | Target is multimodal: irreducible spread **18.6°** from two frames | E8 |
| 2 | Plateau **43–45°** immune to capacity, loss metric, cohort weighting, length, contact-timing oracle, two angular parameterisations, symmetry | E9–E13 |
| 3 | Five heads beat one by **10.15°** on best-of-K, clearing a matched-spread jitter null by **19.88°** | E15 |
| 4 | Averaging those five heads **reproduces the plateau** (46.72 vs control 45.72) | E15 |
| 5 | Head choice is **0.96× chance** at near-identical observations (126 pairs) — genuine outcome multimodality, not input routing | E16 |
| 6 | A pure mean-estimator (direct 9D under squared Frobenius) lands at **46.7**, exactly where the mean lands | R1 run |

### The strategic consequence, which reorders everything

Finding 5 says head choice carries no information about the observation. That has
a hard implication: **no learned selector can beat chance either.** A mixture
cannot be turned into a better point predictor by training something to choose
among its heads.

So the project now has two separable goals, and they need different metrics:

* **(i) the benchmark number** — the best single pose obtainable. Its ceiling is
  set by finding 1 at roughly 18.6–25°, not by zero.
* **(ii) the actual contribution** — modelling the *distribution*. This is also
  what the renders need: a resting pose that is *plausible*, not one averaged
  between two plausible ones.

Point-estimate error alone can no longer be the headline metric. Distributional
metrics must be reported alongside it from Stage 2 onward.

### And a correction to the earlier plan

R1 and R2b are **not independent**, contrary to `ARCHITECTURE_REVAMP_V1.md` §3.
Fixing the estimator while keeping a point-estimate objective moves the model
*toward* the conditional mean — finding 6 is that prediction confirmed. R1 must
be tested **in combination with** a non-mean objective, never sequenced before it.

---

## Stages, most important first

Each stage is independently valuable and independently resumable. Stop after any
stage and the work so far still stands.

### Stage 1 — Can the mixture commit? *(no training, minutes)*

`probes/e17_pose_extraction.py` — already running.

Given the K poses, compare every way of collapsing them into one: chordal mean
(known: 46.72), **medoid**, **geodesic median**, confidence-pick, against the
single-head control (45.72) and the best-of-K oracle (35.57).

The mean is the *worst* choice for a multimodal set — it sits between modes and
corresponds to no valid pose. The medoid returns a pose the model actually
predicted, and needs no ground truth.

* **A deployable estimator beats 45.72** → a result today, and a constructive
  fix rather than only a diagnosis.
* **Only best-of-K beats it** → the diversity is real but uncommittable, which
  is the honest case for going distributional. Say so plainly rather than
  quoting an oracle number.

**Highest value per unit cost in the whole plan, and it is already free.**

---

### Stage 2 — Does it replicate at scale? *(~20 GPU-hours, 5 cells)*

`run_stage2_dose_response.csh` — K ∈ {1, 2, 3, 5, 8}, **full 1584 rigid pool**,
16 passes per episode (matching the R1 run so the numbers are comparable),
seed 42.

Everything downstream rests on E15, and E15 is one K, one seed, 200 episodes.
This is the foundation.

**What makes it stronger than E15:** a dose-response. One K=5 point that
improves is suggestive; best-of-K falling monotonically in K is what
multimodality looks like, and a flat curve across five values would be much
stronger evidence *against* than one point could ever be.

Reported per cell: best-of-K, medoid, chordal mean, mode spread, **and the
distributional metrics** — coverage of the true outcome by the K-sample set, and
predicted spread against E8's measured 18.6°.

Run the jitter null (`e15_null_control.py`) against each K. It is cheap and
without it the numbers are not entitled to an interpretation.

---

### Stage 3 — The corrected R1: objective × head *(~16 GPU-hours, 4 cells)*

**Blocked on a code fix; do not run before it.**

`{kabsch, direct9d} × {single head, best-of-5}` — the cell nothing has covered.

The prediction, stated in advance so it can be wrong: direct9d **loses** under a
point objective (already observed, −5.5°) and should **not lose**, and may win,
under best-of-K — because the Frobenius-mean pathology only bites when you are
estimating a mean.

**Required repair first.** In the current direct9d path,
`output.rotation = _project(raw.detach())`, so three rotation terms carry no
gradient to the head: `angular_velocity` (0.25), `angular_acceleration` (0.10),
`rigid_fit` (0.25) — 0.60 of 2.35 units of rotation objective, removed from one
arm only. The two angular terms are the *only* temporal coupling in the
objective, so direct9d currently trains with no supervision tying consecutive
frames together while kabsch has it.

All three have matrix-space forms needing no orthonormality:
* rigid fit — `reference_shape @ raw` vs `reference_shape @ target`, a linear map;
* angular velocity / acceleration — first and second differences of `raw` against
  the same differences of the target, in Frobenius distance.

**Also required:** a convergence criterion, not a step cap. In the R1 run kabsch
converged (validation flat over 12k steps) while direct9d was still descending at
the cap — its best validation *was* its final validation. Equal steps is not
equal convergence; this is the trap that invalidated the first E11 width
comparison.

---

### Stage 4 — Contact tokens, second seed *(~8 GPU-hours, 2 cells)*

`{kabsch} × {contact off, on}`, seed 123.

Contact tokens gave +0.558 (kabsch) and +0.981 (direct9d) on one seed, and
`kabsch_contact_on` at **41.62°** is the best validation number in the project's
record. But this project has produced ±0.3° swings that were noise, so a 0.56°
effect on one seed is suggestive, not established.

Cheap, low-risk, and settles the one clean positive in the R1 run. Slot it into
any idle GPU time — it does not block anything.

---

### Stage 5 — Generative head (R2b) *(multi-day; gated)*

**Gate: only if Stage 2 shows a dose-response and Stage 3 confirms the
interaction.** If either fails, the diagnosis is wrong and this would be weeks
spent on a false premise.

Flow matching or a small DiT on the pose-token sequence, whole horizon at once,
with geodesic and translation terms as auxiliaries on top of the generative
objective. ObjectForesight's weights (λ_R=2.0, λ_trans=20.0, λ_vel=0.5,
λ_acc=0.1) are a starting point rather than something to re-derive.

Evaluated **distributionally** — sample quality and calibration against E8's
18.6°, not only a point error.

---

## Interruption resilience

The lab may restart mid-run, so every stage is built to be re-invoked with the
same command and continue where it stopped.

**Per-cell granularity.** Each stage is a loop over independent cells. A cell
writes `runs/<stage>/cells/<cell>.json` **atomically** (temp file, then rename)
only on completion, with `"complete": true` inside.

**Two-level resume.**
* *Between cells* — the launcher skips a cell whose result file exists, parses,
  and carries `complete: true`. All three conditions, because an earlier bug in
  this project had an interrupted run write `results: []` and an
  existence-only check then skipped it permanently. A file that exists but fails
  either test is treated as absent and the cell reruns.
* *Within a cell* — the probe checkpoints model, optimiser, LR state, and curve
  at every interval, and reloads them on restart. Worst case an interruption
  costs one interval, not one cell.

**Never blocked by its own output.** No stage refuses to start because a results
file exists; re-invocation is the resume path. Use a fresh `RUNNAME` for a
genuinely fresh experiment.

**Signals.** SIGINT/SIGTERM set a flag and the run saves at the next checkpoint
rather than dying immediately — so a scheduler shutdown loses at most one
interval. Note the consequence: after `kill`, the process keeps running until it
reaches that checkpoint.

**Status at a glance.** `stage_status.py <stage>` lists every cell as done /
partial (with step reached) / not started, so a restarted lab session can see
what remains without reading logs.

### Operational notes

* Create the log **before** anything can fail, or an early exit leaves an empty
  directory and no diagnosis.
* Never overwrite a shell script while it is running — bash reads scripts by byte
  offset and will execute fragments of the new file. Use a fresh filename.
* Pipe through `grep --line-buffered`, or a monitored log stays empty for hours.

---

## What I would cut if time runs short

Stages 1 and 2 alone support the central claim and are publishable as a
diagnosis: *the plateau is mean collapse over a genuinely multimodal target, and
here is the measurement chain that establishes it.* Stage 3 strengthens it,
Stage 4 is a footnote, Stage 5 is the constructive half.

The negative results are the asset. Do not drop them for the sake of a better
headline number.
