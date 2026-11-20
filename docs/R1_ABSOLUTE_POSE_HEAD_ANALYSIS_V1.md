# R1 (absolute pose head) — analysis of `runs/absolute_pose_head_v1`

**Date:** 2026-09-10
**Run by:** another agent, via `probes/lab/run_absolute_pose_head.csh` (commit `4b0e116`)
**Design:** 2×2, {kabsch, direct9d} × {contact tokens off, on}, full rigid pool
(1584 episodes), 16 passes each, seed 42, width 128

---

## Reported result

| | contact off | contact on | contact gain |
|---|---|---|---|
| kabsch | 42.181 | **41.623** | 0.558 |
| direct9d | 47.651 | 46.669 | 0.981 |

direct9d is **5.5° worse**. Taken at face value this refutes R1. It should not
be taken at face value: the arms did not receive the same objective, and they
did not receive the same amount of convergence.

---

## Confound 1 — direct9d was trained on ~26% less rotation supervision

`Direct9DAbsoluteRotation.forward` returns `projected = self._project(raw.detach())`.
Detaching is correct for keeping SVD out of the training graph, and
`variant_losses.py` correctly routes the main term through `raw_matrix`. But
three further rotation terms are computed from `output.rotation`, which on this
path is **detached and therefore carries no gradient to the head**:

| term | weight | kabsch | direct9d |
|---|---|---|---|
| `final_rotation` | 1.00 | live | live (raw) |
| `rotation_key` | 0.25 | live | live (raw) |
| `rotation_event` | 0.50 | live | live (raw) |
| `provisional_rotation` | 0.50 | live | live |
| `angular_velocity` | 0.25 | live | **dead** |
| `angular_acceleration` | 0.10 | live | **dead** |
| `rigid_fit` | 0.25 | live | **dead** |

0.60 of 2.35 units of rotation objective, removed from one arm only.

The two that matter most are `angular_velocity` and `angular_acceleration`.
They are the **only temporal coupling** in the rotation objective. Direct9D
predicts each frame independently from pooled features, so with those terms dead
it has no supervision at all tying consecutive frames together, while kabsch
does. This is not a small difference in regularisation; it is a different task.

**Fix.** All three terms have natural matrix-space forms that need no
orthonormality, so they can be supervised on `raw` directly:

* rigid fit — `reference_shape @ raw` against `reference_shape @ target` is just
  a linear map and is already well defined for an unconstrained matrix;
* angular velocity / acceleration — supervise first and second differences,
  `raw[:, 1:] - raw[:, :-1]` against the same differences of the target, in
  Frobenius distance.

## Confound 2 — kabsch converged, direct9d did not

Both arms ran 25,344 steps and both are flagged `undertrained: true`, but they
are not undertrained to the same degree:

| arm | last five validation readings | state |
|---|---|---|
| kabsch | 42.08, 42.51, 42.15, 42.19, 42.18 | **flat — converged** |
| direct9d | 48.03, 47.96, 47.88, 47.91, 47.65 | **still descending** |

direct9d's best validation equals its *final* validation, at the last step of the
budget — it was improving when the budget ended. It also started far worse
(57.4 vs 51.9 at 0.5 passes) and spent the whole run catching up.

This is the identical trap that invalidated the first E11 width comparison, and
which `run_capacity_scaling.csh` documents at length: **equal steps is not equal
convergence.** A gap measured between a converged model and one still in descent
is a lower bound on the loser, not a measurement of it.

---

## The finding that actually matters

direct9d did not fail arbitrarily. It converged to the exact quantity E15
identified as the disease.

The direct arm is trained with squared Frobenius distance on an *unconstrained*
matrix. The minimiser of `E‖M − R‖²_F` over unconstrained `M` is exactly `E[R]`,
and SVD-projecting `E[R]` gives `argmin_{Q∈SO(3)} E‖Q − R‖²_F` — the chordal
mean of the outcome distribution.

So direct9d is the **purest possible mean-estimator** of the rotation target.
And it lands where the mean lands:

| quantity | value |
|---|---|
| E15, chordal mean of 5 heads ("committed pose") | 46.72 |
| direct9d, contact on | 46.67 |
| direct9d, contact off | 47.65 |

(E15 trained on 200 episodes and this run on 1584, so these are not strictly
comparable numbers — but the theoretical identity holds regardless of the
arithmetic, and the arithmetic is suggestive.)

Geodesic loss on SO(3), which the kabsch arm uses, is a *different* M-estimator —
robust to outlying modes in a way the squared Frobenius mean is not. That is why
it scores 42 where the explicit mean scores 46.7.

Corroborating: direct9d predicts **smaller** rotations than kabsch (magnitude
31.7 vs 35.6, against a target magnitude of 60.3). Averaging over modes shrinks
the prediction toward identity, and the purer the averaging, the more it shrinks.

### Consequence for sequencing — this corrects an earlier recommendation

I previously advised doing R1 before R2b, on the grounds that they address
independent faults. **That was wrong.** They are not independent:

> Fixing the *estimator* while keeping a point-estimate *objective* moves the
> model toward the conditional mean, not away from it.

A direct pose head under squared Frobenius is the mean-collapse failure in its
most concentrated form. R1 is only worth doing **in combination with** an
objective that is not minimised by the mean — best-of-K, or a generative head.
Running R1 alone, as here, should be expected to make things worse, and did.

---

## The contact-token result

Contact tokens help both heads: +0.558 (kabsch), +0.981 (direct9d), interaction
+0.423. The effect is small, consistent in sign, and roughly additive.

`kabsch_contact_on` at **41.62°** is the best validation rotation error in the
project's record, against the 43–45° band of every earlier probe.

**But this is one seed**, and earlier probes in this project produced ±0.3°
swings that turned out to be noise. A 0.56° effect on a 42° baseline is
suggestive, not established. It needs a second seed before it goes in a paper.

---

## Recommended next steps

1. **Do not record R1 as refuted.** The run does not test the claim it was
   designed to test. It tests "direct 9D under a mean-seeking loss with 26% of
   the objective removed", and answers that question negatively.
2. **Re-run R1 with the objective repaired** (matrix-space forms of rigid fit and
   the angular difference terms) and with a convergence criterion rather than a
   step cap — or at minimum, a budget long enough that direct9d's curve is flat.
3. **Then combine, do not sequence:** direct9d head × best-of-K objective. That is
   the cell the evidence now points at, and no run has covered it.
4. **Second seed for the contact tokens**, which is cheap and would settle the
   one clean positive in this run.

## Note on naming

`summary.txt` labels this run "E16", which collides with
`probes/e16_head_assignment.py` (the multimodality test). Suggest renaming this
one E17 in the record.
