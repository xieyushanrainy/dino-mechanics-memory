# Step 3, three versions, three hosts — runbook

Each version tests a **different hypothesis**, not a different hyperparameter, so a
null on one does not waste the others. All three write the same artifact and are
scored by the same command, which is what makes three machines comparable.

> **Where the time actually goes, measured.** All three are dominated by trunk
> forward passes at ~1.5 s/episode, not by training:
>
> | | trunk forwards | training | total |
> |---|---|---|---|
> | A | 1408 (harvest, cached) + hull enumeration | seconds | **~45 min** |
> | B | **one per step**, 3200 steps | — | **~32 min** |
> | C | 1008 (prepare, cached) | 3.5 min | **~30 min** |
>
> So **B is the one that benefits most from a GPU**: it runs the trunk inside its
> training loop, while A and C pay for it once and cache. If you have one fast host,
> give it B.
>
> **Before anything else, on whichever host builds it first:** the two caches below
> are properties of the DATA, not of any version, and every scoring run reads them.
> Build once, copy to the other hosts or to a shared path.
>
> ```
> PYTHONPATH=src:. python -m \
>   experiments.rotation_rigid_prior_twopass_v1.probes.e63_prediction_io --build-truth
> PYTHONPATH=src:. python -m \
>   experiments.rotation_rigid_prior_twopass_v1.probes.e63_prediction_io --build-difficulty
> ```
> ~5 min and ~25 min respectively, CPU.

---

## The three hypotheses

| | tests | addresses | does **not** address | cost |
|---|---|---|---|---|
| **A** `e64_version_a_face_tilt` | plausibility is a property of the output space, and the readout failed only as a *correction* | resting plausibility; the 47.9% instability caveat | the path (83° injection) | **minutes** after a ~40 min harvest |
| **B** `e65_version_b_scale_head` | the mixture is anti-calibrated because it has no channel to express uncertainty | anti-calibration, measured at −0.246 | plausibility; the path | **~40 min** |
| **C** `e66_version_c_trajectory_flow` | the path problem and the distribution problem are one problem | the path; distributional output | committed error, which sampling is penalised on | **~30 min** |

---

## Host 1 — version A

Hull faces as a learned prior, with the tilt **predicted** rather than snapped.

The shelved readout pinned the pose exactly onto a face. A real resting pose sits
**8.82° off** its nearest face, and pinning it there is where the **47.9% unstable
against ground truth's 7.9%** came from. This predicts the face *and* the tilt, with
the truth's own tilt as the target.

```
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e64_version_a_face_tilt \
  --device cpu --train-episodes 1200 --epochs 25 \
  --out runs/plan_v3/step3_a_predictions.npz
```

The first run harvests stable faces for 1200 train + 208 validation episodes and
caches them to `step3_a_cache.pt`; re-runs reuse it and take minutes, so sweeping
`--epochs`, `--hidden` and `--tilt-weight` is cheap.

**Success:** instability rate well under the oracle face's 47.9%, with the resting
error at least matching the shelved readout's 40.10°. **Watch:** `spike` will
probably fire — A still produces an endpoint. That is expected, not a failure.

---

## Host 2 — version B

A mixture that predicts its own bandwidth.

The Voronoi bandwidth has always been a **global constant**, so the model's only way
to say "I am uncertain here" was to move hypotheses apart, and nothing in the loss
asked it to do that per episode. Last night: NLL training improved the density
(0.927 → 0.694) and made calibration **worse** (−0.162 → −0.246). This adds the
missing channel.

```
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e65_version_b_scale_head \
  --device mps --heads 5 --episodes 400 --max-steps 3200 \
  --base-bandwidth 20 --out runs/plan_v3/step3_b_predictions.npz
```

Resumable: `--resume auto`, state every 400 steps. Use `--device cuda` on the lab
host.

**Success:** the controlled calibration correlation turns **positive**. That would
make "the model knows when it does not know" true for the first time here.
**Watch:** if the predicted scale comes out nearly constant (the script warns, and
`e63` reports calibration as unmeasurable), the channel exists but training did not
use it — try a larger `--lr` on the scale head or a wider `--base-bandwidth`.

---

## Host 3 — version C

Flow matching over whole trajectories in the Lie algebra.

Every correction tried so far substitutes an **endpoint** and then has to invent a
path to it; the readout's cost was **83° of rotation where the truth holds ~20°**. A
trajectory sampler never substitutes anything. And `e59` says a sampler is right for
the uncertainty too: the initial axis predicts the rotation to 14.1° at frame 5 and
only 57.5° by frame 15, so the correct output is tight early and wide late — which no
point predictor can represent.

```
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e66_version_c_trajectory_flow \
  --device cuda --episodes 800 --max-steps 12000 \
  --samples 5 --out runs/plan_v3/step3_c_predictions.npz
```

**A corrected cost estimate.** An earlier version of this runbook called C "hours".
Measured, the velocity field trains at **1.4 ms/step**, so the whole training loop is
seconds and the version is dominated by `prepare()` — one trunk forward per episode,
cached. That is why `--max-steps` defaults to **150000** rather than 12000: at 12000
steps over 800 episodes the field sees 15 passes, which is not enough to fit a
distribution and would have been read as "flow matching does not work" when it only
meant "undertrained". 150000 steps is ~3.5 minutes.

**It is still built to be interrupted,** because an interrupted `prepare()` is
expensive even when the training is not. `--resume auto` restores field weights,
optimiser state, step count **and the RNG generator state** — that last matters here
specifically, because training draws fresh noise every step, so resuming without it
would silently continue a different experiment. Checkpoints are written atomically
(temp file plus rename) every `--save-every 500` steps, so a kill mid-write cannot
truncate them. Prepared trajectories are cached separately since they cost a trunk
forward per episode. A resume whose field width, frame count or condition dimension
differ from the saved state is **refused**, not silently continued.

To interrupt: Ctrl-C or kill. To continue: re-run the identical command.

**Success:** `spike` and `frozen` rates at or below the trunk baseline's 8% / 25%,
*and* a Voronoi NLL competitive with 0.694. **Expect** its committed error to be the
worst of the three — sampling is penalised by error-to-truth, which is the whole
argument of the retrospective. Judge it on motion and density.

---

## Scoring, once artifacts exist

Copy the `.npz` files (and their `.json` sidecars) to one machine:

```
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e63_prediction_io \
  --predictions runs/plan_v3/step3_a_predictions.npz \
                runs/plan_v3/step3_b_predictions.npz \
                runs/plan_v3/step3_c_predictions.npz
```

CPU, no training, a few minutes. Reference points it prints:

| | |
|---|---|
| arm A single head, committed | **40.08°** |
| step-1 wta / nll arms, committed | 44.61° / 44.18° |
| step-1 nll arm, Voronoi NLL @bw25 | **0.694** |
| step-1 arms, calibration controlled | −0.162 / −0.246 |
| seated descent (shipped), frozen rate | **83%** |

## Reading the comparison — pre-registered

Written before any of the three has run.

- **No version is expected to improve the committed pose.** Both step-1 arms made
  it worse than a single head, and `K6` §8 said in advance that a distribution does
  not give a better point answer. A version that only fails there has not failed.
- **A is the plausibility test, B is the calibration test, C is the motion test.**
  Each should be judged primarily on its own column; crediting one for another's
  metric is how this project has misread results before.
- **If C's `spike` and `frozen` beat the trunk's while its NLL is competitive, it is
  the answer** regardless of its committed error, because it is the only one that
  can produce a physical path.
- **If B's calibration goes positive and nothing else moves, that is still the most
  valuable single result**, because calibration is a precondition for any
  distributional deliverable and nothing in this project has ever had it.
- **If all three are null**, the measurements in the retrospective stand as the
  project's conclusion: the input does not determine the outcome, and the remaining
  error is a floor rather than a defect.
