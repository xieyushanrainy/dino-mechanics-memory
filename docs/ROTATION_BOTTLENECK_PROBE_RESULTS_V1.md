# Rotation bottleneck probes: results

## Material passport

- Recorded: 2026-08-29 (overnight autonomous session)
- Baseline under test: `experiments/rotation_rigid_prior_twopass_v1`,
  checkpoint `runs/rotation_rigid_prior_twopass_physical_v1/seed42/best.pt`
  (209 epochs, selected epoch 208, validation objective `1.4786`)
- Split: validation only. **Sealed test not opened.**
- Existing checkpoints, launchers, `src/`, `config/` and manifests: unmodified
- New code is confined to
  `experiments/rotation_rigid_prior_twopass_v1/probes/`
- Companion documents: `ROTATION_FAILURE_DIAGNOSIS_V1.md` (audit),
  `ROTATION_ESSENTIAL_PROBLEMS_AND_TEST_PLAN.md` (test plan)

This document records measurements. Where a measurement contradicts a claim in
either companion document, that is stated explicitly rather than reconciled.

---

## Executive summary

**The bottleneck is not the loss, not the Kabsch head, and not training
duration. It is that rotation has no angular state, so the model cannot infer
rotation from the observation and falls back on a horizon-averaged constant.**

Five measurements carry this:

1. After 209 epochs the trunk beats *predicting no rotation at all* by
   **19.5% on rigid and 3.7% on soft** (44.6 vs 55.4 deg; 41.4 vs 43.0 deg).
   The leave-one-out Frechet mean of the targets *is* identity, so that floor is
   the honest baseline, not a strawman.
2. Predicted angular speed is flat at **0.4-1.0 deg/frame** against a rigid
   target that runs **8.0 -> 0.6 deg/frame**. The model has no free-flight phase
   and no contact decay.
3. The observed inter-frame rotation, already a model input, predicts H1
   rotation to **1.1 deg** where the model scores **18.8 deg** — worse than
   predicting nothing.
4. The unmodified baseline loss **micro-overfits a 163.7 deg episode down to
   1.86 deg**, so neither the architecture's expressiveness nor the geodesic
   objective is what caps validation at 43 deg.
5. Composing the output on an integrated omega prior **made it worse**
   (66.3 vs 49.9 deg), ruling out the cheap version of the angular-state fix.
   In the same matched sweep, `chordal` and a rigid/soft family weight moved
   the number by **0.12 and 0.29 deg** — i.e. the objective is not the
   constraint.

Three claims in the companion documents do not survive contact with data: the
`17.2 vs 49.2` shrinkage headline is a **cohort mixture artifact** (rigid is
0.54, soft has collapsed to 0.11); the geodesic gradient is **U-shaped, not
angle-independent** as `ROTATION_FAILURE_DIAGNOSIS_V1.md` 3.3 states; and
lowering the angular Huber `beta`, the doc's item 3 repair, **changes the
gradient by 0.07%**.

Roughly half the residual error is **axis**, not magnitude (rigid axis gap 46.7
deg), so every promotion gate written on the magnitude ratio can be satisfied
while the pose stays visibly wrong.

Recommended order is in section 7: split rigid/soft rotation supervision and fix
the metrics first (cheap, direct evidence), then build integrated angular
velocity with contact gating (where the headroom is), then chordal as one-line
hygiene. Section 7.4 lists what to stop working on.

---

## 0. Checkpoint migration (blocking issue, resolved)

The baseline `best.pt` **cannot be loaded at HEAD**. Commit `2633b68` narrowed
the initial node encoder from `Linear(22, 128)` to `Linear(20, 128)` by removing
the two duplicated `input_mask` columns, so `load_state_dict(strict=True)` fails
with a shape mismatch.

The removed columns are constant `1` on active points and the layer output is
multiplied by `point_mask`, so their contribution `w15 + w16` is exactly an
extra bias. Folding them into the bias is therefore a faithful migration:

```text
new_weight = old_weight[:, [0..14, 17..21]]
new_bias   = old_bias + old_weight[:, 15] + old_weight[:, 16]
```

Verified `max |old - new| = 3.576e-07` on masked output (float32 noise).
Implemented in `probes/migrate_input_mask_checkpoint.py`; migrated artifact at
`runs/probes_rotation_v1/baseline_best_migrated.pt`. All probes below use it.

**Action required:** any future comparison against the 209-epoch baseline must
go through this migration, or the arms are not comparable.

## 0b. MPS is safe for this model, and 9x faster

A single train step costs **10.60 s on CPU** and **1.17 s on MPS**.

MPS emits `aten::linalg_svd: an autograd kernel was not registered ... may lead
to silently incorrect behavior`, which is alarming given that the Kabsch SVD
backward is exactly what is under investigation. It was checked directly:
CPU-vs-MPS agreement is `forward 3.2e-07`, `backward relative error 9.5e-07`.
The warning is spurious for this use; **MPS training is numerically sound here**
(`PYTORCH_ENABLE_MPS_FALLBACK=1` required).

---

## 1. E1 — predictability floor and axis/magnitude decomposition

`probes/e1_predictability_floor.py`, all 416 validation rollouts, no training.
All values are degrees. `identity` is the error of predicting no rotation;
`frechet_loo` is the leave-one-episode-out chordal mean of cohort targets at
that horizon, i.e. the best predictor that uses **no per-episode information**
(see limitation 6).
`oracle_magnitude` keeps the model's predicted axis but substitutes the target's
angle; `oracle_axis` keeps the model's angle but substitutes the target's axis.

### rigid (n=208)

```text
              metric     mean      H1      H8     H16     H30     H40     H59
               model     44.6    18.8    27.6    42.5    51.0    52.2    53.1
         provisional     46.1    18.5    28.1    44.8    52.9    54.0    54.5
            identity     55.4     8.3    44.5    53.1    61.9    62.4    62.2
         frechet_loo     55.6     8.4    44.8    53.4    62.2    62.7    62.5
         omega_prior     84.6     1.1    28.8    77.6   104.4   104.0   106.9
    oracle_magnitude     33.1     2.2    15.5    31.5    39.7    40.1    39.7
         oracle_axis     31.6    18.1    20.9    28.5    36.3    37.2    38.3
    axis_gap_degrees     46.7    19.4    32.9    49.0    50.3    51.2    54.0
 predicted_magnitude     29.7    26.4    28.3    29.3    30.1    30.3    29.9
    target_magnitude     55.4     8.3    44.5    53.1    61.9    62.4    62.2
```

### soft_body (n=208)

```text
              metric     mean      H1      H8     H16     H30     H40     H59
               model     41.4     2.1     2.8    43.9    47.5    54.6    59.2
            identity     43.0     0.1     5.7    46.0    49.8    56.7    60.3
         frechet_loo     43.0     0.1     5.7    46.3    50.0    56.8    60.2
         omega_prior     42.9     0.1     5.4    46.2    49.7    56.8    60.3
    oracle_magnitude     27.9     0.1     1.1    26.6    34.1    37.8    48.0
         oracle_axis     38.8     2.0     2.5    42.6    44.6    51.2    54.9
    axis_gap_degrees     69.7    92.8    33.5    55.4    67.0    74.7    83.7
 predicted_magnitude      4.7     2.1     3.4     3.5     5.2     5.5     5.4
    target_magnitude     43.0     0.1     5.7    46.0    49.8    56.7    60.3
```

### 1.1 The unconditional floor is identity

`frechet_loo` matches `identity` to within `0.2` deg in every cohort and at
every horizon. The chordal mean of the target distribution *is* identity: the
targets are spread symmetrically about it. So "predict no rotation" is not a
strawman baseline, it is the optimal information-free predictor.

Against that floor:

| cohort | model | floor | gain |
|---|---:|---:|---:|
| rigid | 44.6 | 55.4 | **19.5%** |
| soft_body | 41.4 | 43.0 | **3.7%** |
| all | 43.0 | 49.2 | 12.6% |

After 209 epochs and 10.9 hours, the trunk is worth **6.2 deg over predicting
identity** in aggregate. The rigid branch does extract real signal; the soft
branch extracts almost none.

### 1.2 The headline "magnitude shrinkage" number is a mixture artifact

Both companion documents report `predicted 17.2 deg vs target 49.2 deg`
(ratio `0.35`) as evidence of magnitude shrinkage. Split by cohort:

- rigid: `29.7` vs `55.4` — ratio `0.54`
- soft: `4.7` vs `43.0` — ratio `0.11`

The aggregate is averaging a partially-working rigid branch with a soft branch
that has essentially collapsed to identity. **The rigid shrinkage is roughly half
as severe as the aggregate implies**, and the aggregate ratio is not a
meaningful quantity to gate on. `ROTATION_FAILURE_DIAGNOSIS_V1.md` promotion
gates and `ROTATION_ESSENTIAL_PROBLEMS_AND_TEST_PLAN.md` section 8 both gate on
the pooled ratio; they should gate per cohort.

Separately, the `rotation_magnitude_ratio` logged in `history.json` (`0.505`) is
a mean of per-batch ratios, aggregated in `training.py:234`. The true aggregate
is `17.22 / 49.17 = 0.350`. The logged figure flatters the model.

### 1.3 The model predicts a nearly horizon-independent rotation magnitude

This is the strongest single finding and neither companion document identifies
it.

```text
rigid   predicted magnitude by horizon:  26.4  28.3  29.3  30.1  30.3  29.9
rigid   target    magnitude by horizon:   8.3  44.5  53.1  61.9  62.4  62.2
```

Predicted magnitude varies by `3.9` deg across the entire 59-frame horizon while
the target varies by `53.9` deg. The model has learned an almost constant pose
offset whose direction varies somewhat, not a rotation that develops over time.

The consequence at H1 is that **the model is worse than identity**: it predicts
`26.4` deg of rotation where the truth is `8.3` deg, scoring `18.8` deg of error
against identity's `8.3`. It over-rotates at short horizons and under-rotates at
long ones. Describing this as "shrinkage toward the conditional mean" is wrong;
it is an absence of horizon conditioning on rotation magnitude.

This is direct support for P0.3 (no angular temporal state) as a primary cause,
above the loss-geometry hypotheses.

### 1.4 Roughly half the error budget is axis, not magnitude

For rigid, `oracle_magnitude` reaches `33.1` and `oracle_axis` reaches `31.6`,
from a model error of `44.6`. Neither dominates; correcting either one alone
recovers about `12` deg. The mean angle between the predicted and target
rotation **axis** is `46.7` deg for rigid and `69.7` deg for soft (a uniformly
random axis pair averages `90` deg).

So a fix that only restores magnitude caps out around `33` deg for rigid. Any
promotion gate written purely in terms of the magnitude ratio can be satisfied
while the pose stays visibly wrong.

For soft, `oracle_axis` barely helps (`41.4 -> 38.8`) and the axis gap of `69.7`
deg is close to uninformative. Soft rotation is, on this data, largely
unlearnable.

### 1.5 The soft cohort is half the training signal and contributes almost none

Soft beats the floor by `3.7%`, its axis is near-random, and its predicted
magnitude has collapsed to `4.7` deg. It nonetheless supplies 50% of the
rotation gradient under the current 1:1 balanced sampling with no family weight.
This raises P1.5 from "moderate" to a leading candidate.

### 1.6 Confirmations of prior measurements

- `omega_prior` (constant observed angular velocity, unconditionally
  extrapolated) scores `84.6` deg on rigid against identity's `55.4`. This
  reproduces `ROTATION_FAILURE_DIAGNOSIS_V1.md` section 4.2 (`84.596`) exactly,
  which cross-validates the probe.
- The two-pass A2 repair is nearly inert at convergence: `provisional 46.1` vs
  `final 44.6`, a `1.5` deg improvement from the boundary-conditioned second
  pass.

---

## 2. E2 — where the rotation gradient budget actually goes

`probes/e2_gradient_budget.py`, 24 rigid validation episodes sampled with a
stride of 8 across the rigid population (so no single UID's rollouts dominate),
frozen baseline weights, **no optimizer step is ever taken**. The objective here
is rotation-only; COM terms are excluded so the measurement is not diluted.

### 2.0 A synthetic reference first

`||dL/dR||_F` at `R_pred = I` as a function of the target angle, computed
analytically before touching the model:

```text
err_deg |     geodesic      chordal       log-L2        geo^2
      1 |      15.7960       0.0247       1.7321       0.1755
     15 |       1.0651       0.3692       1.7520       0.1775
     45 |       0.3898       1.0824       1.9238       0.1949
     90 |       0.2757       2.0000       2.7207       0.2757
    150 |       0.5513       2.7321       9.0690       0.9189
    179 |      15.7914       2.8283     309.9767      31.4072
```

Geodesic is **U-shaped with its minimum at 90 deg**. Chordal is the only one of
the four that is monotone in error and bounded across the whole range; log-map
L2 and squared geodesic both blow up near `pi`.

Note this contradicts `ROTATION_FAILURE_DIAGNOSIS_V1.md` section 3.3, which
states that the non-squared geodesic makes gradient magnitude "nearly
independent of the angle". That is true of `dL/dtheta`, but in *parameter*
space the geodesic gradient carries a `1/sin(theta)` factor, so it is inverted
rather than flat. The doc's conclusion (that frame weighting is wrong) is right;
its stated mechanism is not.

### 2.1 On real data, the geodesic objective spends its budget on already-correct frames

Error distribution over the 1416 sampled frames, and the share of total
per-frame rotation gradient each bucket receives:

| error bucket | frames | share of frames | geodesic share | chordal share |
|---|---:|---:|---:|---:|
| 0-5 deg | 79 | 5.6% | **27.9%** | 0.5% |
| 5-15 deg | 335 | 23.7% | **36.8%** | 5.8% |
| 15-30 deg | 419 | 29.6% | 19.7% | 16.0% |
| 30-60 deg | 216 | 15.3% | 5.3% | 16.6% |
| 60-90 deg | 106 | 7.5% | 1.8% | 13.5% |
| 90-135 deg | 128 | 9.0% | 2.2% | 20.7% |
| 135-180 deg | 133 | 9.4% | 6.4% | 26.8% |

Mean per-frame gradient reproduces the synthetic U-shape exactly:
`1.02e-1` at 0-5 deg, falling to `4.88e-3` at 60-90 deg, rising to `1.39e-2` at
135-180 deg. **A frame that is already within 5 deg receives 21x more gradient
than a frame that is 60-90 deg wrong.**

Aggregated:

- geodesic gives **64.7% of its gradient to the 29.2% of frames already within
  15 deg**, and only **15.7% to the 41.2% of frames more than 30 deg wrong**;
- chordal reverses this: **77.3% to frames more than 30 deg wrong**, 6.3% to
  frames within 15 deg.

Pre-clip total parameter gradient norm is `2.982` (geodesic) and `2.245`
(chordal), both well above `clip_grad_norm_(..., 1.0)`. **Every step is
clipped**, by roughly 3x, so only the relative allocation across frames
determines what is learned. That makes the reallocation above the substantive
difference between the two objectives, not a scale detail.

This is the mechanism the companion documents were reaching for, now measured.

### 2.2 The angular terms are inert, and lowering the Huber knee does not rescue them

Reconstructing the last validation epoch from `history.json`:

```text
rotation_total = 0.239 (final) + 0.053 (key) + 0.131 (event) + 0.123 (provisional)
               + 0.0018 (ang.vel) + 0.0003 (ang.acc) + 0.018 (rigid_fit) = 0.565
total          = 1.0 * 0.348 + 2.0 * 0.565 = 1.479   (logged: 1.4786)
```

The two angular terms together contribute **0.36%** of the rotation objective.
`angular_velocity` in the training history is flat across the entire 209-epoch
run (`0.00711` at epoch 1, `0.00715` at epoch 209) — it is never optimised.

Dropping the Huber knee from `beta=0.01` to `beta=1e-3` raises the angular term
from `0.00497` to `0.00690` but leaves the gradient allocation **bit-for-bit
unchanged** and the total pre-clip norm at `2.980` versus `2.982` — a `0.07%`
change. Per-step target rotations are ~`0.83` deg/frame, which after `pi`
normalisation is `0.0046`, far inside any reasonable Huber knee.

**So item 3 of the diagnosis's recommended order is implemented but has no
effect, and the obvious repair (lower beta) does not fix it.** For these terms
to matter they need a different normalisation or a much larger weight, not a
smaller knee. This should be retested before anyone spends a run on it.

### 2.3 The Kabsch offset field is not starved, but a direct target doubles its gradient

Per-module gradient norms (rotation-only objective):

| module | geodesic | chordal | geodesic + offset aux |
|---|---:|---:|---:|
| token | 1.738 | 1.302 | 3.053 |
| initial_node | 1.587 | 1.275 | 2.690 |
| blocks | 0.977 | 0.721 | 1.544 |
| com_head | 0.850 | 0.556 | 1.308 |
| final_kabsch.motion | 0.792 | 0.584 | **1.495** |
| provisional_kabsch.motion | 0.266 | 0.226 | 0.259 |
| final_kabsch.body | 0.190 | 0.140 | **0.397** |
| boundary_to_point | 0.116 | 0.075 | 0.163 |
| final_kabsch.confidence | 0.081 | 0.073 | 0.081 |
| provisional_kabsch.confidence | 0.022 | 0.024 | 0.021 |
| boundary | 0.020 | 0.014 | 0.027 |

`final_kabsch.motion` is the fifth largest gradient in the model, so **C1 /
P1.4's "the SVD backward starves the offset head" is not supported** in its
strong form. The auxiliary offset target still nearly doubles it (`0.792 ->
1.495`) and doubles `final_kabsch.body`, supplying a dense path that bypasses
the SVD — worth testing, but as conditioning, not as rescue from starvation.

Two secondary observations:

- both `confidence` heads receive ~10x less gradient than their `motion`
  counterparts, so the Kabsch weighting is barely being learned;
- `provisional_kabsch.motion` gets 3x less gradient than `final_kabsch.motion`
  despite carrying a direct `0.5`-weighted loss.

`boundary_to_com` shows exactly zero gradient here. That is correct and not a
finding: `com_delta` is applied *after* `provisional_position` is used to build
`final_gap`, so it cannot reach `final_rotation`, and this probe excludes the
COM terms.

---

## 3. E3 — micro-overfit: the architecture and the current loss are both fine

`probes/e3_micro_overfit.py`. One rigid validation episode, selected as the
highest mean target rotation in the cohort (`163.67` deg — a hard case, not a
gentle one). Random initialisation, seed 42, AdamW, lr `5e-4`, 800 steps,
`clip_grad_norm_(1.0)` as in training. Objective: **the current baseline loss,
unmodified**.

```text
   step    1  rot=163.67  pred_mag=  0.08  tgt_mag=163.67  |g|= 4.33
   step  100  rot= 34.01  pred_mag=159.33  tgt_mag=163.67  |g|=30.29
   step  200  rot= 15.51  pred_mag=161.17  tgt_mag=163.67  |g|=28.65
   step  400  rot=  4.14  pred_mag=165.27  tgt_mag=163.67  |g|=29.73
   step  800  rot=  1.86  pred_mag=163.94  tgt_mag=163.67  |g|=21.32
```

**The unmodified baseline drives rotation error from `163.67` deg to `1.86` deg
on a single episode, and its predicted magnitude tracks the target to within
`0.3` deg.**

This is the most consequential result in this document, because it falsifies the
leading hypothesis of both companion documents and of my own prior analysis:

- the architecture **can represent** large, horizon-varying rotation — the
  `max_offset` ceiling, the Kabsch parameterisation and the SVD backward are all
  adequate;
- the geodesic objective **can optimise** it, from a near-identity start
  (`pred_mag = 0.08` deg at step 1) through the exact gradient regime E2
  characterises as badly conditioned;
- therefore the gradient inversion measured in E2, although real and
  reproducible, **is not what caps the model at 43 deg on validation**.

Per the test plan's own decision table (section 9), "both current and repaired
models micro-overfit, only repaired generalises" points at *inductive bias and
conditioning*, not at the optimisation path or the loss metric.

The reconciliation with E2 is that a micro-overfit removes the one thing the
gradient-allocation problem acts on: **conflict between episodes**. With a
single episode there is no distribution to average over, so a poorly allocated
but non-zero gradient still reaches the right answer. Gradient allocation can
only matter when episodes disagree.

### 3.1 What this redirects attention to

The failure is that the model cannot **predict** rotation from the observation,
not that it cannot express or fit one. That is consistent with every E1 number:

- it beats the information-free floor by only 19.5% on rigid and 3.7% on soft;
- its predicted axis is 46.7 deg (rigid) and 69.7 deg (soft) from the target's;
- it emits an almost horizon-independent magnitude, i.e. it has defaulted to a
  prior rather than a per-episode inference.

Note the remaining E3 arms (`chordal`, `offset_aux`, `angular_beta`,
`combined`, `baseline_noclip`) were **not run**. Once the control fits to
`1.86` deg, "can the other objectives also fit one episode" is nearly
information-free, and the machine time was reallocated to E4, where the arms
are tested on the thing that actually fails. This is a deliberate deviation
from the planned sequence.

---

## 4. E1b — the model has essentially no angular dynamics

E1 was re-run with an added per-step angular speed series
(`geodesic(R_t-1, R_t)` in deg/frame), which is the sharpest statement of the
section 1.3 finding.

```text
rigid (n=208)          mean      H1      H8     H16     H30     H40     H59
predicted_step_speed    0.6     0.4     0.9     0.7     0.7     0.5     1.0
   target_step_speed    2.5     8.0     6.2     3.1     1.6     1.0     0.6

soft_body (n=208)      mean      H1      H8     H16     H30     H40     H59
predicted_step_speed    0.2     0.1     0.7     0.2     0.3     0.2     0.2
   target_step_speed    5.3     0.1     4.8     6.2     7.9     5.7     3.3
```

The rigid target has an unmistakable physical profile: it rotates at **8.0
deg/frame at H1** — which matches the `7.29` deg/frame observed inter-frame
rotation recorded in the diagnosis — and **decays monotonically to 0.6
deg/frame by H59** as contact damps it. That is free flight followed by
settling.

The model predicts a flat `0.4-1.0` deg/frame with no decay. It is **20x too
slow at H1** and roughly correct only at H59, where the object has stopped.
It has not learned angular dynamics; it has learned a horizon-averaged constant.

The soft profile is different again (rotation *builds* to 7.9 deg/frame at H30
rather than decaying) and the model tracks none of it, predicting a flat `0.2`.

### 4.1 A free, parameter-free prior beats the trained model by 17x at H1

Reading the rigid table across predictors at H1:

| predictor at H1 | rotation error |
|---|---:|
| `omega_prior` (integrate observed step rotation) | **1.1 deg** |
| `identity` (predict no rotation) | 8.3 deg |
| **trained model** | **18.8 deg** |

The observed angular velocity is already computed inside the model
(`_masked_step_rotation`, used to build `rigid_prior_rotation` and fed in as a
token) and it determines the H1 rotation almost exactly. The model's output
ignores it and is **17x worse than simply integrating it**, and worse than
predicting nothing at all.

Tracking the crossover across horizons (rigid):

```text
horizon      H1     H8    H16    H30    H40    H59
omega       1.1   28.8   77.6  104.4  104.0  106.9
model      18.8   27.6   42.5   51.0   52.2   53.1
identity    8.3   44.5   53.1   61.9   62.4   62.2
```

Constant-`omega` extrapolation is dominant to about **H8**, ties the model
there, and becomes actively harmful from H16 onward as it spins through
contact. This is the quantitative version of the diagnosis's section 4.2
remark that the useful structure is "constant `omega` until a predicted impact,
then a learned contact impulse". The measurements now bound where the handover
must occur.

---

## 5. Synthesis: what the bottleneck actually is

Reading E1, E1b, E2 and E3 together, the evidence separates cleanly into what
is *not* the bottleneck and what is.

### 5.1 Ruled out or demoted by measurement

| Hypothesis | Source | Verdict |
|---|---|---|
| Architecture cannot represent large rotation | C1 / P1.4 | **Ruled out.** E3 fits a 163.7 deg episode to 1.86 deg. |
| The geodesic objective blocks optimisation | diagnosis item 1 | **Demoted.** Its gradient allocation is genuinely inverted (E2) but it still optimises a single episode from near-identity to 1.86 deg. |
| The Kabsch SVD backward starves the offset head | C1 / P1.4 | **Not supported.** `final_kabsch.motion` is the 5th largest gradient in the model. |
| Angular velocity/acceleration terms need a smaller Huber knee | diagnosis item 3 | **Ruled out as a fix.** `beta` 0.01 -> 1e-3 changes the total gradient by 0.07% and the allocation not at all. |
| More training | P2.6 | **Ruled out.** Rotation is converged by epoch ~30 of 209; epochs 30-209 bought 2.4 deg. |
| `max_offset` ceiling, Kabsch target degeneracy, masked-point contamination | diagnosis section 5 | Remain ruled out; E3 is consistent with this. |

### 5.2 The bottleneck

**The model cannot infer rotation from the observation, and the specific thing
it fails to use is angular dynamics.**

Three independent measurements converge on this:

1. It beats the information-free floor by only **19.5% (rigid)** and **3.7%
   (soft)**, after 209 epochs (E1 1.1).
2. Its predicted angular speed is flat at `0.4-1.0` deg/frame against a target
   that runs `8.0 -> 0.6` deg/frame; it has no free-flight phase and no contact
   decay (E1b).
3. The observed inter-frame rotation, which is already an input, predicts H1
   rotation to `1.1` deg while the model scores `18.8` deg — **worse than
   predicting nothing** (E1b 4.1).

The model is not shrinking toward a conditional mean under uncertainty. It has
defaulted to a *horizon-averaged constant pose offset* because nothing in the
architecture carries angular state from one frame to the next: rotation is an
absolute per-frame regression, so "rotate a bit, in a plausible direction, the
same amount at every horizon" is a local optimum it can reach without ever
modelling motion.

### 5.3 Corrections to the companion documents

Recorded so the next reader does not re-derive them:

1. **The `17.2 vs 49.2` magnitude-shrinkage headline is a cohort mixture
   artifact.** Rigid is `29.7 / 55.4` (ratio 0.54); soft has collapsed to
   `4.7 / 43.0` (ratio 0.11). Gate per cohort, never on the pooled ratio.
2. **`ROTATION_FAILURE_DIAGNOSIS_V1.md` section 3.3's mechanism is wrong.**
   Geodesic gradient is not "nearly independent of the angle" in parameter
   space; it carries `1/sin(theta)` and is U-shaped with its minimum at 90 deg.
   The conclusion (frame weighting is wrong) survives; the reasoning does not.
3. **Diagnosis item 1 (chordal) is correctly motivated but is not the primary
   fix.** E2 confirms chordal reallocates 64.7% -> 6.3% of gradient away from
   already-correct frames, but E3 shows the geodesic loss is not what blocks
   learning.
4. **Diagnosis item 3 is implemented and inert, and the natural repair fails.**
   See 5.1.
5. **Both documents' promotion gates are written on quantities that can be
   satisfied without fixing the pose.** Magnitude ratio can be driven to 1.0
   while the axis stays 46.7 deg wrong. Any gate should include an explicit
   axis-error term.
6. The baseline `best.pt` **cannot be loaded at HEAD** without the section 0
   migration.

---

## 6. E4 — matched short-horizon ablation

`probes/e4_truncated_ablation.py`. All arms share seed 42, data order, model
size, optimiser and schedule; 8 epochs, 120 draws/epoch, `max_batches=120`.

Two deliberate deviations from the original plan, both taken on the evidence
above:

1. **8 epochs, not 30.** The 209-epoch baseline reached `45.4` deg rotation
   error by epoch 10 against a final `43.0` deg, so epochs 10-209 bought
   `2.4` deg. Eight epochs captures the bulk of any arm's movement, which is
   what ranking needs. If two arms land within ~1 deg of each other this should
   be read as "no separation detected at this budget", not as a null result.
2. **The combined-loss arm was replaced by an architecture arm.** E3 showed the
   loss is not what blocks learning, so ranking loss variants was the wrong bet
   for the remaining budget. `omega_residual` tests the leading hypothesis
   instead.

**Validation caveat:** `max_batches=120` truncates the validation loader to a
fixed 120-rollout prefix (the loader is `shuffle=False`). Note `max_batches` is
passed to *both* loaders in `training.py:410-411`, but `draws_per_epoch=120`
already makes the train loader exactly 120, so **the training epoch is not
truncated** — it is the same size as the original `train.py` default. Only
validation is capped (416 -> 120). This is identical
across arms so the ranking is sound, but absolute values here are a biased
subset estimate and are **not** comparable to the full 416-rollout numbers in
E1. On this subset the target magnitude is `54.93` deg, versus `49.17` on the
full split.

### 6.1 The `omega_residual` arm

The learned Kabsch rotation is composed as a residual on the integrated
observed-omega prior, `R_t = R_prior_t @ R_delta_t`, in row-vector convention.
Because the Kabsch `motion` head is zero-initialised, `R_delta = I` at step 0
and the model **starts exactly at the omega prior** — the predictor that scores
`1.1` deg at H1 — and has only to learn the contact correction.

Applied at the output only: the boundary graph inside the model is still built
at the non-residual provisional pose, so this is a partial test of the idea.

### 6.2 `omega_residual` result: a clean negative

```text
omega_residual   ep1 rot=68.87  ep4 rot=68.06  ep8 rot=66.33   (predmag 46.5, target 54.93)
baseline         ep1 rot=54.56                                  (predmag  0.81)
```

Over 8 epochs the residual arm moves `68.87 -> 66.33` deg, i.e. **2.5 deg**,
and finishes **worse than predicting identity** (`54.93` on this subset) and
worse than the baseline's very first epoch.

Seeding rotation with the observed angular velocity therefore **does not work
in this form**, and the reason is instructive. The prior is `Exp(t * log(R_obs))`
with `R_obs` around 8 deg/frame, so by H59 it has integrated roughly 470 deg of
rotation. The learned residual must *cancel* almost all of that, and cancelling
a large divergent prior is a harder regression than predicting absolute
orientation from scratch. The arm inherits `omega_prior`'s known long-horizon
failure (`104` deg at H30 in E1) and cannot undo it within the budget.

This is a useful narrowing rather than a dead end. It rules out the cheap
version of the P0.3 / diagnosis-item-6 idea and points specifically at the
expensive version:

- **do not** compose the output on a fixed, unconditionally integrated prior;
- **do** predict a per-frame angular velocity `omega_t`, integrate
  `R_t = R_{t-1} Exp(omega_t dt)`, initialise `omega_0` from the observed step
  rotation, and gate damping on predicted contact.

The difference matters: in the integrated form the network controls angular
velocity at every step and can decelerate at contact, whereas in the residual
form it is handed a divergent trajectory and asked to subtract it.

---

## 7. Recommendations

Ordered by evidence strength per unit of work, not by the order of the
companion documents.

### 7.1 Do first — cheap, and the evidence is direct

**(a) Split rigid and soft rotation supervision (P1.5, diagnosis 3.3).**
The soft cohort beats the information-free floor by `3.7%`, its predicted axis
is `69.7` deg from target (near-random), and its predicted magnitude has
collapsed to `4.7` deg — yet under 1:1 balanced sampling with no family weight
it supplies half the rotation gradient. This is a one-line family weight. The E4
`soft_quarter` arm moved it by only `0.29` deg at 8 epochs and one seed, which
is inside the no-separation band — see 6.4 for why that does not retire the
argument, which rests on measured target properties rather than on that arm. Note this is a *rotation* weighting change
only; soft deformation supervision should be left alone.

**Implementation trap, found while building the arm.** The obvious way to add a
family weight is to fold it into the existing normalised weighted mean:

```python
weighted_mask = rotation_mask * family_weight
loss = (error * weighted_mask).sum() / weighted_mask.sum()
```

At `batch_size=1` — which is what `loaders()` uses — every frame in the batch
carries the *same* family weight, so it cancels exactly between numerator and
denominator and **the weight is a silent no-op**. It must scale the rotation
objective instead:

```python
loss = (error * rotation_mask).sum() / rotation_mask.sum()
rotation_total = family_scale * (loss + ...)
```

This matters because `physical_losses.compute_v42_global_losses` aggregates the
same way, so restoring the upstream v42 family weight there — which the
diagnosis section 3.3 recommends — would do nothing unless it is applied
outside the normalisation. This is the same batch-size-1 subtlety the test plan
notes for `rigid_fit` in P1.5.

**(b) Report rotation metrics per cohort and per horizon, every epoch (P2.5).**
Nothing above was visible from `history.json`, which logs pooled scalars. Add
predicted-vs-target magnitude, axis gap, and angular speed, split rigid/soft.
Also fix `rotation_magnitude_ratio`: it is currently a mean of per-batch ratios
(`training.py:234`), reading `0.505` where the aggregate is `0.350`.

**(c) Put axis error into every promotion gate, and gate per cohort.**
Both companion documents gate on the pooled magnitude ratio, which can be driven
to 1.0 while the axis stays 46.7 deg wrong (E1 1.4). A gate that cannot fail on
a visibly wrong pose is not a gate.

### 7.2 Do next — this is where the headroom is

**Give rotation an integrated angular state with contact gating (P0.3,
diagnosis item 6).** This is the only hypothesis left standing after E1b, E3
and E4 6.2, and the measurements bound its design:

- the target's rigid angular speed runs `8.0 -> 0.6` deg/frame (free flight,
  then contact damping); the model emits a flat `0.4-1.0` and has no such phase
  structure;
- the observed inter-frame rotation is already an input and predicts H1 to
  `1.1` deg where the model scores `18.8` deg;
- constant-`omega` extrapolation is dominant to about **H8** and actively
  harmful from **H16**, so the handover to a learned contact correction belongs
  in that window;
- E4 shows composing the output on a fixed integrated prior **fails** — the
  residual must cancel ~470 deg of accumulated rotation by H59.

So the shape is: predict `omega_t` per frame, integrate
`R_t = R_{t-1} Exp(omega_t dt)`, initialise `omega_0` from the observed step
rotation, and let a contact-gated term damp it. `V42RotationAwareSurrogate`
already contains `rotation_dynamics` and `contact_rotation_mode` branches that
the deployed model constructs with `False` (P0.3); they are the natural
starting point rather than a new implementation.

Instrument it with the E1/E1b probes from day one — predicted-vs-target angular
speed by horizon is the metric that will show whether it works, and none of the
existing evaluators report it.

### 7.3 Do because it is one line, but do not expect it to fix rotation

**Switch the trunk objective from `rotation_geodesic` to `rotation_chordal`**
(diagnosis item 1). E2 confirms the reallocation is real and large (64.7% ->
6.3% of gradient away from already-correct frames), and chordal is the only
metric tested that is both monotone in error and bounded. But E3 shows the
geodesic loss still optimises a 163.7 deg episode down to 1.86 deg, and E4
measures the change at **0.12 deg** on a matched 8-epoch run. This is
conditioning hygiene, not the bottleneck. Keep geodesic degrees as the reported
metric.

Do it anyway, for two reasons: it is one line, and E4 6.3 shows it is the only
arm that raised predicted rotation magnitude (`17.42` vs `15.11`), which is the
behaviour you want present once the axis problem is fixed. It is a change worth
having in place *before* the angular-state work, not a change worth measuring on
its own.

### 7.4 Stop spending time on these

| Item | Why |
|---|---|
| Lowering the angular Huber `beta` | E2: `0.01 -> 1e-3` changes total gradient by 0.07% and allocation not at all. The terms need different normalisation or far larger weight. |
| "SVD backward starves the offset head" | E2: `final_kabsch.motion` is the 5th largest gradient in the model. |
| `max_offset` ceiling, Kabsch degeneracy, masked-point contamination | Already ruled out in the diagnosis; E3 is consistent. |
| More epochs / LR sweeps | Rotation converged by epoch ~30 of 209. |
| Direct point-offset auxiliary as a *fix* | It doubles `final_kabsch.motion` gradient (E2) and is worth keeping as conditioning, but E3 removes the premise that the offset path is what blocks learning. |

### 7.5 Not addressed by any of this: the resting-pose symptom

P0.4 is untouched and remains structurally true: the selected V3 expert is
trained linear-only with `axis_angle` frozen at zero, and
`material_routed_contact.py` returns `rotation=global_output.rotation`
unconditionally. **No trunk improvement can reach the deployed resting pose
until the router preserves an expert rotation.** That work is independent of
everything above and should not be started until the trunk produces a rotation
worth preserving.

---

## 8. Limitations

Read these before acting on section 7.

1. **E3 is a single episode, one seed, one objective.** It establishes that the
   architecture and the current loss *can* fit a hard rotation trajectory. It
   does not establish that they fit *every* episode, and the planned comparison
   arms (`chordal`, `offset_aux`, `angular_beta`, `combined`,
   `baseline_noclip`) were not run.
2. **E4 uses a truncated 8-epoch horizon and a truncated 120-rollout validation
   prefix.** Rankings are matched and therefore meaningful; absolute values are
   biased subset estimates and are not comparable to E1's full-split numbers.
   Arms landing within ~1 deg should be read as "not separated at this budget".
3. **E4 is one seed (42).** Both companion documents require two seeds before
   promotion. Nothing here is promotion evidence.
4. **The `omega_residual` arm applies the residual at the output only.** The
   boundary graph inside the model is still built at the non-residual
   provisional pose, so it is a partial test of angular seeding. Its negative
   result rules out the *cheap composition*, not the integrated-state design.
5. **E2's objective is rotation-only.** COM terms are excluded, which is why
   `boundary_to_com` shows zero gradient there. Do not read that as a defect.
6. **E1's `frechet_loo` is leave-one-episode-out, not leave-one-UID-out.**
   Rollouts of the same UID remain in the pool, so the information-free floor is
   if anything slightly optimistic. It matches `identity` to within 0.2 deg
   regardless, so the conclusion is not sensitive to this.
7. **Everything is validation-only, on seed-42 splits. The sealed test was never
   loaded**, and no deployed checkpoint, launcher, config, manifest or `src/`
   file was modified.

## 9. Reproduction

```bash
conda activate mpm-dino-poc
export PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1

# 0. Migrate the pre-2633b68 baseline checkpoint (required at HEAD).
python experiments/rotation_rigid_prior_twopass_v1/probes/migrate_input_mask_checkpoint.py \
  --checkpoint runs/rotation_rigid_prior_twopass_physical_v1/seed42/best.pt \
  --output runs/probes_rotation_v1/baseline_best_migrated.pt

# 1. Predictability floor, axis/magnitude split, angular speed (~10 min, CPU).
python -m experiments.rotation_rigid_prior_twopass_v1.probes.e1_predictability_floor \
  --dataset new_datasets --manifest data/manifests/rigid_multiboundary_v2.json \
  --config config/rigid_multiboundary_v2.json \
  --checkpoint runs/probes_rotation_v1/baseline_best_migrated.pt \
  --output runs/probes_rotation_v1/e1_with_angular_speed.json --device cpu

# 2. Gradient budget by error bucket and module (~10 min, MPS).
python -m experiments.rotation_rigid_prior_twopass_v1.probes.e2_gradient_budget \
  --dataset new_datasets --manifest data/manifests/rigid_multiboundary_v2.json \
  --config config/rigid_multiboundary_v2.json \
  --checkpoint runs/probes_rotation_v1/baseline_best_migrated.pt \
  --output runs/probes_rotation_v1/e2_gradient_budget.json \
  --device mps --episodes 24 --stride 8

# 3. Micro-overfit one hard rigid episode (~17 min/arm, MPS).
python -m experiments.rotation_rigid_prior_twopass_v1.probes.e3_micro_overfit \
  --dataset new_datasets --manifest data/manifests/rigid_multiboundary_v2.json \
  --config config/rigid_multiboundary_v2.json \
  --output runs/probes_rotation_v1/e3_micro_overfit.json \
  --device mps --steps 800 --lr 5e-4 --family rigid --rank 0 --arms baseline

# 4. Matched ablation sweep (~40 min/arm, MPS).
runs/probes_rotation_v1/run_e4.sh
```

Artifacts: `runs/probes_rotation_v1/`. Probe sources:
`experiments/rotation_rigid_prior_twopass_v1/probes/`.

Machine: Apple Silicon, `mpm-dino-poc`, torch 2.8.0, MPS. `PYTORCH_ENABLE_MPS_FALLBACK=1`
is required (`linalg_svd` has no MPS autograd kernel); see section 0b for the
correctness check.

### 6.3 Full sweep result: the loss arms do not separate

All arms: seed 42, 8 epochs, 120 draws/epoch, `max_batches=120`, identical data
order. Rotation error in degrees on the 120-rollout validation prefix
(target magnitude `54.93`).

| arm | epoch 1 | epoch 8 | vs baseline | predicted magnitude |
|---|---:|---:|---:|---:|
| `baseline` | 54.56 | **49.88** | — | 15.11 |
| `soft_quarter` (rigid 1.0 / soft 0.25) | 54.53 | **49.59** | −0.29 | 14.74 |
| `chordal` | 54.52 | **49.76** | −0.12 | 17.42 |
| `omega_residual` | 68.87 | **66.33** | **+16.45** | 46.47 |

Two conclusions, one firm and one provisional.

**Firm: composing rotation on an integrated omega prior is decisively worse.**
`omega_residual` is `16.5` deg behind baseline and finishes worse than
predicting identity. This is far outside any noise band and does not need a
second seed to be believed as a *negative*. See 6.2 for why.

**Provisional: none of the loss or weighting arms separate.** `baseline`,
`soft_quarter` and `chordal` land within `0.29` deg of each other — inside the
~1 deg band declared in section 6 as "not separated at this budget". At one
seed and 8 epochs this is **not** evidence that these changes are worthless;
it is evidence that they are not worth much *relative to the gap that matters*,
which is the 44.6-vs-55.4 deg headroom against the information-free floor.

Read alongside E3, the picture is consistent: the objective is not what is
limiting this model, so re-weighting the objective moves it very little.

One detail worth keeping: `chordal` produces the largest predicted magnitude
(`17.42` vs baseline `15.11`), which is exactly what E2 predicts from its
gradient reallocation toward large-error frames. It buys more rotation
magnitude and still does not reduce error — because, per E1 1.4, the axis is
wrong. That is a small, direct confirmation that magnitude is the wrong thing
to optimise for on its own.

### 6.4 What this does not say

`soft_quarter` failing to separate does **not** retire recommendation 7.1(a).
The soft-cohort argument in E1 1.5 rests on measured properties of the target
(near-random axis, collapsed magnitude, 3.7% over floor), not on this arm.
A weight of `0.25` at 8 epochs on one seed is a weak test of it; the arm was
included because it was cheap, not because it was decisive.

### 6.5 A misreading to avoid: `omega_residual` did not "recover magnitude"

`omega_residual` finishes with `predicted_magnitude = 46.47` deg against a
target of `54.93`, versus baseline's `15.11`. It is tempting to read this as the
arm having escaped the near-identity hedge, with its worse geodesic error
explained as "right magnitude, wrong axis", and to conclude it deserves a longer
run. Two measurements say otherwise.

**The magnitude is inherited, not learned.** Across all 8 epochs it moves
`46.95 -> 46.47`. That is the omega prior's own magnitude, fixed by
construction; training does not modify it. Nothing was recovered.

**Its angular velocity is twice as wrong as baseline's.** The logged
`angular_velocity` is a Huber *error* on `predicted_omega - target_omega`
(`probes/variant_losses.py:147`), so lower is better. `omega_residual` reports
`0.0153` against baseline's `0.0079`. Read as a rate rather than an error it
appears to support the arm; read correctly it condemns it.

**The trend does not support a longer run:**

| arm | ep1 -> ep8 | last 4 epochs |
|---|---:|---:|
| `baseline` | −4.68 deg | −1.12 deg |
| `omega_residual` | −2.55 deg | **−0.38 deg** |

It improves at roughly a third of baseline's rate, from a start 14 deg worse,
and is flattening. Closing the 16.5 deg gap at −0.38 deg per 4 epochs would take
on the order of 170 epochs with a decaying slope.

The general caution — that a short horizon can under-rank an arm that starts
worse and converges better — is right, and is why section 8 limitation 2 exists.
It just does not apply here.

---

## 10. E5 — the integrated angular-velocity arm (implemented, not yet run)

Section 7.2's recommendation, built. Code:
`probes/omega_integrated_model.py`, `probes/e5_omega_integrated.py`,
launcher `probes/lab/train_rotation_omega_integrated.csh`.

```text
omega_t = gate_t * omega_observed + delta_t
R_t     = R_{t-1} @ Exp(omega_t)              (row-vector, sequential)
```

`gate_t` is a per-frame scalar in (0,1) from a small head that sees the pooled
physical features **and the signed boundary distance**, so damping can be
contact-conditioned. `delta_t` is a zero-initialised correction that can change
the axis. Both heads are zero-initialised, so the model *starts* at the observed
free-flight prior and learns where to damp it.

The two-pass structure is retained and made pose-consistent: the boundary graph
is built at the integrated provisional pose rather than at a rotation that is
later discarded, which also closes P0.2 for this arm.

### 10.1 Why this is not E4's `omega_residual`

Both start from the observed omega. The difference is what the network is asked
to do afterwards:

| | `omega_residual` (failed) | `omega_integrated` |
|---|---|---|
| prior | fixed, `Exp(t·log R_obs)` | the *starting value* of a controlled variable |
| network's job | cancel ~470 deg of accumulated rotation by H59 | set the spin rate each step |
| can it decelerate at contact? | no — the prior is outside its control | yes, that is exactly what `gate_t` does |

### 10.2 Single-episode evidence that the mechanism works

400 steps on the same 163.7 deg rigid episode E3 used (local, MPS):

```text
step    1  rot= 76.45  H1= 2.72  H30= 47.05  H59= 76.17  gate[first10]=0.982  gate[last10]=0.982
step  200  rot= 78.80  H1= 0.89  H30= 58.92  H59=  8.36  gate[first10]=0.984  gate[last10]=0.978
step  300  rot= 65.37  H1= 1.13  H30=  6.43  H59= 19.11  gate[first10]=0.984  gate[last10]=0.781
step  400  rot= 46.09  H1= 1.41  H30= 11.98  H59=  8.33  gate[first10]=0.978  gate[last10]=0.709
```

**The gate separates by horizon**: it keeps spinning early (0.978) and damps
late (0.709). That is "tumble, then settle" being learned, and it is the
behaviour the entire hypothesis rests on. H1 stays at 1-3 deg throughout, i.e.
the free-flight prior is preserved rather than destroyed.

Two honest caveats:

1. **It micro-overfits *worse* than the baseline** (46.09 at step 400 versus
   the baseline's 4.14 in E3). That is expected and is the point: a scalar gate
   plus a small delta has far less freedom to memorise an arbitrary 59-frame
   orientation sequence than 59 free absolute rotations. Whether the constraint
   is a useful inductive bias or merely a capacity ceiling is precisely what the
   lab run decides. Do not read the micro-overfit gap as a failure.
2. **`gate_bias` is untuned.** `sigmoid(2.0)=0.88` is the default because
   `sigmoid(4.0)=0.982` sits on the flat tail (local gradient 0.018 versus
   0.105). A single-episode comparison did not cleanly separate them — the
   bias-4.0 run reached a larger gate swing by step 400, but at an unmatched
   step count. Exposed as `--gate-bias`; revisit if the arm underperforms.

### 10.3 What to look at, and what would falsify it

Rotation error alone cannot answer this experiment's question — a lower number
could just be a better constant. The diagnostics logged every epoch are:

- `predicted_step_speed` vs `target_step_speed` — does the predicted angular
  speed acquire the target's decaying profile (`8.0 -> 0.6` deg/frame)?
- `omega_gate_last10` — does the gate learn to damp late frames?

**Supports the hypothesis:** predicted step speed develops a decaying profile,
`gate_last10` falls well below its starting value, and rotation error drops
below the control.

**Falsifies it:** rotation error improves while step speed stays flat and the
gate stays near its initial value — that would mean the arm found a better
constant, not angular dynamics, and the "no angular state" diagnosis would need
revisiting.

**Also falsifies it:** the arm converges above the identity hedge, as
`omega_residual` did. Being unable to beat "predict no rotation" after
convergence would mean the integrated parameterisation is a capacity ceiling
rather than a useful bias.

---

## 11. E5 result — the integrated arm was run, and the goal was not achieved

Lab run, CUDA, seed 42, 200-epoch ceiling with patience 20, `max_batches=120`.
Artifacts: `runs/rotation_omega_integrated_v1/`.

| arm | epochs | best ep | rotation | predicted magnitude | predicted step speed | target step speed | gate last10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `control` | 200 | 183 | **48.40** | 18.39 | 0.51 | 4.14 | — |
| `omega_angular` | 151 | 131 | **48.07** | 27.62 | 0.49 | 4.14 | 0.002 |

`+0.33` deg, inside the declared no-separation band. Identity hedge on this
prefix is `54.93`.

### 11.1 The optimiser switched the mechanism off

```text
epoch   gate_mean  gate_last10  step_speed    rot
    1      0.879      0.878        4.16     68.31
    5      0.828      0.834        3.91     67.86
   10      0.202      0.100        0.96     51.03    <- collapse
   20      0.164      0.010        0.75     49.42
  131      0.116      0.002        0.49     48.07
```

Between epochs 5 and 10 the damping gate collapsed and rotation error fell
`67.9 -> 51.0`. Training found that the fastest loss reduction is to **switch
off the observed angular velocity** and revert to the near-static hedge. At
convergence `gate_last10 = 0.002`: fully closed at late frames.

Predicted step speed ends at `0.49` against a target of `4.14` — statistically
identical to the control's `0.51`. **No angular dynamics were learned.** Per
section 10.3 this is the falsifying outcome, in its stronger form: the model was
handed angular dynamics and rejected them, rather than failing to find them.

### 11.2 The one real win is confined to the airborne phase

| H | control | omega | delta |
|---|---:|---:|---:|
| 1 | 10.97 | **0.87** | +10.09 |
| 8 | 20.25 | 14.97 | +5.28 |
| 16 | 50.76 | 51.84 | −1.07 |
| 30 | 54.21 | 55.64 | −1.43 |
| 59 | 56.41 | 56.11 | +0.30 |

A 12x improvement at H1 that survives the gate collapse, gone by H16, mildly
negative from H16-H40. The usable window matches E1b's prediction exactly.

## 12. E6 — contact timing is not the missing information either

`probes/e6_contact_timing_oracle.py`, all 416 validation rollouts, no training.
Parameter-free predictors handed the **ground-truth** contact frame. Mean GT
contact frame `14.6 / 59`; `84%` of episodes contact at all.

### rigid (n=208), degrees

```text
      predictor    mean     pre    post     H1     H8    H16    H30    H59
       identity    55.4    22.3    57.8    8.3   44.5   53.1   61.9   62.2
     omega_full    84.6     4.2    90.9    1.1   28.8   77.6  104.4  106.9
     omega_hold    45.6     4.2    48.7    1.3   24.3   44.1   54.2   55.0
omega_decay_0.5    45.1     4.2    48.2    1.2   22.4   43.5   53.9   54.9
          model    44.6    16.8    46.8   18.8   27.6   42.5   51.0   53.1
  hybrid_oracle    43.7     4.2    46.8    1.8   25.2   42.5   51.0   53.1
```

`hybrid_oracle` uses the free observed-omega prior while airborne and hands over
to the trained model at the GT contact frame — i.e. a **perfect contact-timing
predictor**, which is the best any contact-aware method could do.

### 12.1 The three conclusions

**Contact timing is not the gap.** `omega_hold`, given the exact contact frame,
scores `45.6` — *worse* than the trained model's `44.6`. My section 7.2
hypothesis, that the model fails because it cannot time contact, is wrong.

**The ceiling on this entire direction is 0.9 deg.** A perfect contact oracle
combined with the free pre-contact prior reaches `43.7` against the model's
`44.6` — a 2% gain, and that is an *upper bound* requiring information no model
has. There is nothing material left to win from the observed angular velocity.

**All the error is post-contact, and it is not reducible by these means.**
Contact occurs at frame 14.6 of 59, so ~75% of the horizon is post-contact.
There: identity `57.8`, model `46.8`, oracle-contact `48.7`. The model already
extracts real post-contact signal (a 19% gain over identity) and no predictor in
this family beats it.

The airborne phase tells the opposite story — `4.2` deg for the free prior
versus `16.8` for the trained model, a 4x gap the model genuinely leaves on the
table. But airborne frames are too small a share of the horizon for that to
matter: capturing all of it is worth `0.9` deg.

### 12.2 What this means for the project

The trained trunk is within **2% of the achievable ceiling** for deterministic
rotation prediction from two observed frames, across every method tested here.
That reframes the whole investigation: `44.6` vs an identity floor of `55.4` is
not a symptom of a broken trunk, it is close to what this problem formulation
permits.

Four independent interventions now agree — the loss metric (E4), the family
weight (E4), a fixed omega prior (E4), and a controlled integrated omega (E5) —
and E6 bounds the remaining headroom at 0.9 deg. **Further architecture work on
rotation in this formulation is not where gains are.**

Honest scope on that claim: it bounds *deterministic* prediction under the
current geodesic objective. It does not bound a formulation that predicts a
distribution over post-contact outcomes, which is the one direction these
measurements do not close off.

---

## 13. E7 — the angular contact expert was run, and failed its primary gate

Lab run, CUDA, seed 42, 92 epochs (early stopped, best 72), stability weight
2.0. Artifacts: `runs/angular_contact_expert_v1/`. Implementation and gates:
`experiments/angular_contact_expert_v1/README.md`.

| gate | linear-only | angular | verdict |
|---|---:|---:|---|
| **unstable_rest_fraction** | 0.4667 | **0.4791** | **regressed — this was the target** |
| support_margin | 1.7546 | 1.7354 | ~1% |
| false_floating_rate | 0.0336 | 0.0345 | marginally worse |
| penetration_fraction | 0.0000 | 0.0000 | held |
| rotation_degrees | 48.2145 | 48.0983 | +0.12, trivial |
| rest_angular_speed | 0.5029 | 0.5597 | 11% worse |
| panels (floor/single/edge/corner) | 41.97/43.57/58.79/90.03 | 41.80/43.59/58.65/89.91 | within noise |

### 13.1 Two of the three causes are defects in this experiment

**The objective was mis-weighted.** `stability_weight=2.0` assumed the term was
O(0.1-1); it is O(7). The stability term ended up **85% of the total objective**
(14.67 of 17.30), squeezing the rotation, floating and support terms into the
remaining 15%.

**The stability surrogate optimises the wrong statistic.** `stability_loss` fell
`7.72 -> 7.34` while `unstable_rest_fraction` *rose* `0.467 -> 0.479`. A mean of
squared hinges is dominated by frames already far past the threshold; it pulls
those down while letting near-boundary frames drift across. The training signal
and the gate metric genuinely diverge. Both are correctable.

### 13.2 The third cause is structural, and is the finding

```text
epoch  1   correction_size 0.02227
epoch 92   correction_size 0.02371     (+6.5% in 92 epochs)
           support_gap     unchanged at 0.00146
           penetration     0.0 throughout
```

**The expert barely acted.** Even with 85% of the gradient budget aimed at
stability, its angular correction grew 6.5% over 92 epochs and the stability
term moved 5%. Capacity is not the constraint: `max_angle` is `1.5708`, i.e.
90 degrees.

**CORRECTED 2026-09-04.** The original text here claimed the cause was
*authority* — that `angular_gate = strength * sigmoid(...)` is near zero outside
a narrow impact window, so the layer cannot act on a resting body. **That is
wrong, and was asserted from reading the code rather than measuring it.**

Measured `contact_strength` on 40 rigid validation episodes:

```text
  GT-rest frames   0.645
  impact frames    0.683
  airborne         0.111
```

The gate is as open at rest as at impact; only free flight closes it. With
`max_angle = 1.5708`, an angular correction of up to ~58 degrees was available
at rest and the layer simply did not use it.

So E7's failure has a different cause. Two are measured and fixable — the
mis-scaled weight (18.5.1) and the mean-vs-threshold mismatch (18.5.1). A third
is plausible but untested: escaping an unstable balanced pose requires a large
rotation through intermediate poses that may score *worse* on a local margin, so
gradient descent on a local stability measure may face a barrier it cannot
cross. That would explain a correction that stays small despite an open gate,
and it is the hypothesis the corrected rerun tests.

Rescaling the weight and fixing the surrogate is roughly an hour's work and one
more run. It is not obviously worth it: the mechanism that would have to
produce the improvement moved 6.5% while dominating the objective.

---

## 14. E8 — outcome divergence, and a correction to section 12

`probes/e8_outcome_divergence.py`, train + validation pooled, rigid family,
**1792 episodes / 6272 within-UID pairs**, ground truth only, no model loaded.
Pairs share a UID, environment and split, so object, material and scene geometry
are identical and only the launch condition differs.

```text
  obs distance bin   pairs  mean obs      all      pre     post   (divergence, deg)
          0.0-0.25     126      0.10     16.9      2.0     18.6
          0.25-0.5      65      0.37     20.9      5.3     22.4
           0.5-1.0     315      0.81     40.7     12.8     43.1
           1.0-2.0    1618      1.57     60.4     20.0     63.8
           2.0-4.0    3069      2.83     91.7     34.1     96.8
           4.0-inf    1079      5.92    117.0     66.0    121.0

unrelated-pair reference (different UIDs): 89.6
```

### 14.1 The control validates the probe

Pre-contact divergence in the smallest bin is **2.0 deg** — near zero, as
ballistic flight requires — and rises monotonically with observation distance
(`2.0 -> 5.3 -> 12.8 -> 20.0 -> 34.1 -> 66.0`). The descriptor is meaningful and
the pairing is sound, so the post-contact column can be trusted.

### 14.2 Contact amplifies divergence 9x, but the spread is modest

For near-identical starts, divergence goes from `2.0` deg before contact to
**`18.6` deg after** — a 9.2x amplification. That is the chaos, quantified.

But `18.6` is **not** near the unrelated-pair reference of `89.6`. And
divergence rises steeply with observation distance rather than staying flat.
Both say the observation is highly informative: similar launches really do
produce similar outcomes, far more than unrelated episodes do.

### 14.3 This corrects an overclaim in section 12

Section 12.2 stated the trunk is "within 2% of the achievable ceiling". **That
is too strong and should be read as superseded.**

What E6 actually established is narrower: the model is within `0.9` deg of the
best predictor **in the observed-omega family, given oracle contact timing**.
That family — identity, constant omega, omega-until-contact, and a hybrid — is
built entirely from the observed angular velocity. It is not the space of all
functions of the observation.

E8 bounds the information itself rather than a predictor family:

```text
irreducible post-contact pairwise spread     18.6 deg
implied best single-prediction error         ~13   deg   (pairwise / sqrt(2))
model post-contact error (E6)                46.8  deg
unexplained by intrinsic unpredictability    ~34   deg
```

So roughly **three quarters of the model's post-contact error is not explained
by the target being unpredictable.** The observation carries substantially more
rotation information than the trunk extracts.

### 14.4 The caveat that keeps this honest

E8's pairs share a UID, so its bound is: *given this exact object and a
near-identical launch, outcomes differ by 18.6 deg.* The model must generalise
from 198 training UIDs to unseen validation objects, which is strictly harder.

The `~34` deg is therefore an upper bound on the recoverable headroom, and part
of it may be a **sample-complexity / generalisation gap rather than a modelling
failure**. E3 already showed capacity is not the constraint. What E8 removes is
the explanation that the target is simply unknowable.

## 15. E9 — impact violence does not limit predictability

`probes/e9_impact_violence.py`, rigid validation (208 episodes), frozen
baseline. Overall: model `44.6`, identity `55.4`, gap `10.8`.

```text
stratified by peak post-contact angular speed (Q1 = gentlest)
        n   measure    model  identity     gap    gain
 Q1    52     3.276     29.6      33.7     4.1   12.2%
 Q2    52     6.537     33.1      41.3     8.2   19.8%
 Q3    52     9.179     48.1      63.1    15.1   23.9%
 Q4    52    15.076     67.5      83.3    15.8   19.0%

stratified by approach speed        gap: 8.6  9.7  9.1  15.7
stratified by contact episodes      gap: 9.2  5.7 13.0  15.3
```

**The friction hypothesis predicts the opposite of what was measured.** If
impact chaos were the limiting factor, the gap and relative gain would be
*widest* on the gentlest impacts. They are narrowest there (`4.1` deg, `12.2%`)
and widest on the most violent (`15.8` deg, `19.0%`). All three violence
measures agree.

The reason is visible in the identity column: gentle impacts simply contain
less rotation (identity error `33.7` vs `83.3`). There is less to predict, so
less to gain.

### 15.1 The practical implication

Raising floor friction would make impacts gentler, which would **lower the
reported rotation error by shrinking the rotations themselves, not by making
them more predictable.** That is a cosmetic improvement to the metric, and on
this evidence it would if anything reduce the relative gain the model achieves.

**Direction 5 is not supported.** A full dataset regeneration and retrain is
avoided.

---

## 16. E10 — train-split fitting error, and a correction to the overfitting reading

`probes/e1_predictability_floor.py --split train --family rigid`, whole split
(1584 rigid episodes), **eval mode**, frozen baseline.

```text
                        train (1584 rigid)    validation (208 rigid)
model                          47.9                  44.6
identity baseline              60.3                  55.4
gain over identity        12.4 (20.6%)          10.8 (19.5%)
```

### 16.1 There is no generalisation gap

Train error is `3.3` deg **worse** than validation, and the relative gain is
essentially identical. The train split simply contains harder episodes — its
identity baseline is `60.3` against validation's `55.4`.

### 16.2 The apparent gap was a measurement artifact

An earlier reading of the training-loop metric showed an 8-12 deg train/val gap
that appeared to grow with training. That metric is computed **with dropout
active**, on **120 sampled draws** per epoch, with a fresh draw each epoch.
Both effects inflate it and the sampling makes it noisy, which is why it moved
erratically (`1.7 -> 12.1 -> 6.4 -> 11.9 -> 6.7`).

Measured properly — whole split, eval mode — the gap is absent. **Do not read
the `train_metrics` block in `history.json` as a fitting estimate.** It is a
running diagnostic under dropout, not an eval-mode measurement.

### 16.3 The diagnosis this forces

```text
E8 floor (achievable)      ~13-19 deg
train error (eval mode)      47.9 deg     <- ~30 deg above the floor
validation error             44.6 deg
generalisation gap           none
```

**The model cannot fit data it has already seen.** Pure underfitting, no
variance component.

Consequences, stated plainly because they reverse earlier advice in this
document:

- **More data does not address this.** There is no generalisation gap to close.
  Additional objects, and rotation augmentation about the gravity axis, are both
  removed from the recommended path as a primary fix.
- **Capacity, optimisation or inductive bias is the lever**, which is the
  standard response to high training error with no variance.
- E3's single-episode fit to `1.86` deg shows the model can *memorise* one
  trajectory. Fitting 1584 is a different demand, and the failure sits between
  those two scales.

### 16.4 The diagnostic that separates the remaining causes

`probes/e11_capacity_scaling.py` trains on N = 1, 10, 50, 200 episodes and
plots training error against N.

- Error low through N=50 then climbing -> the mapping is learnable and the model
  runs out of **capacity**. Widening is the fix and the curve sizes it.
- Error degrading immediately from N=1 -> the model can memorise but cannot
  **represent** the general function. More parameters will not fix that;
  contact-aware structure would.

### 16.5 Note on the sequence of corrections

This is the third revision of the diagnosis, each forced by a measurement the
previous conclusion had assumed rather than tested:

1. "the target is unpredictable" (E6) -> corrected by E8;
2. "predictable but unlearned, with a generalisation gap" -> corrected by E10;
3. current: "not even fitted on data already seen".

Each correction narrowed the problem. The current reading should be held with
the same provisionality until the capacity-scaling curve is measured.

---

## 17. E11/E12 — capacity, and what actually governs fitting

Three sweeps, all width-comparisons at matched budgets. Full detail in
`runs/capacity_scaling_v2` and `runs/matched_passes_v1`.

### 17.1 Capacity is not the constraint

Equal budget (8000 steps) and equal LR treatment, width 128 vs 256:

| N | width 128 | width 256 |
|---:|---:|---:|
| 1 | 0.11 | 0.11 |
| 5 | 0.43 | 0.46 |
| 20 | **1.92** | 3.27 |
| 50 | **11.35** | 15.35 |

`4x` the parameters (1.32M -> 5.20M) is never better and clearly worse at the
larger N. Scaling the trunk up is ruled out; it is also 3x slower per step.

Two earlier attempts at this comparison were invalid and are superseded: the
first gave every cell a fixed 100 epochs, under which three of four width-256
cells were still descending when the budget ended (N=5 was improving 39% per
checkpoint). Matching epochs does not match convergence — at 4x the parameters
and the same learning rate the wider model needs more steps.

### 17.2 Fitting is governed by passes per episode, not dataset size

With passes per episode held at 160 and N varied (`runs/matched_passes_v1`):

```text
   N=20   14.5 deg      N=100  13.3 deg
   N=50   10.2 deg      N=200  14.8 deg
```

Flat across a 10x range of dataset size. Pooling every run, fit error is a clean
function of passes alone:

| passes/episode | fit error |
|---:|---:|
| 16 (the deployed 209-epoch run) | 47.9 |
| 160 | ~10-15 |
| 400 | 1.9 |
| 1600 | 0.43 |
| 8000 | 0.11 |

So the deployed model's `47.9` deg training error is exactly what ~16 passes
predicts. Not capacity, not representation, not dataset size — undertraining.

## 18. E13 — longer training fits better and generalises no better

`probes/lab/run_full_dataset_long.csh`, full 1584 rigid training episodes,
width 128, targeting 160 passes (253,440 steps). **Stopped at 112,000 steps
(44%, 70.7 passes, 10.6 hours)** because the result was already unambiguous.
Artifacts: `runs/full_dataset_long_v1/`.

```text
                  first half   second half    change
  fit (train)          43.51        32.37     -11.14
  validation           42.52        42.99      +0.47

  fit slope         -1.92 deg per 10k steps
  validation slope  -0.02 deg per 10k steps      <- flat
```

**Training error falls steadily; validation does not move at all** over 108,000
steps. The train/validation gap goes from `-4.2` deg (train *worse* than
validation, i.e. underfitted) to `+11.3` deg and widening.

### 18.1 This corrects section 16

Section 16 measured no generalisation gap and concluded more data would not
help. That measurement was correct but **premature**: a model that has not
fitted its training data cannot show a generalisation gap, because train and
validation are both bad for the same reason. Once it actually fits, the gap
appears.

So section 16.3's removal of "more data" and "augmentation" from the
recommended path is **withdrawn**. They are back, and now properly motivated by
a measured gap rather than assumed.

### 18.2 The ceiling is generalisation, and it has never moved

Validation sits at `43-45` deg across every intervention tried:

| intervention | validation |
|---|---:|
| 209-epoch deployed baseline | 44.6 |
| chordal objective | 49.76 (8-epoch arm) |
| rigid/soft family weight | 49.59 (8-epoch arm) |
| integrated angular velocity | 48.07 |
| width 256 | no better than 128 |
| **10.6 hours of dedicated training** | **44.24** |

The model memorises its ~99 rigid training objects rather than learning a rule
that transfers. That is a generalisation ceiling, and fitting harder cannot move
it.

### 18.3 What this makes live again

- **More objects.** 99 rigid UIDs is very few for a shape-dependent contact
  response. This is the standard remedy for a genuine generalisation gap, and
  E13 establishes that it is one.
- **Rotation augmentation about the gravity axis.** The dynamics are equivariant
  under it and there is no augmentation anywhere in the loaders; rotating `x0`,
  `x1`, `target`, `boundary_point` and `boundary_normal` together is free data
  along that symmetry.
- **Regularisation**, which is meaningful now that the model overfits and was
  not when it underfitted.

### 18.4 Caveat

Best validation observed was `39.09` at step 56,000 against a `44.6` baseline.
The series bounces between 39 and 46 throughout with no trend, so this is most
likely noise; the step-100,000 checkpoint is retained if it is ever worth
checking properly.

### 18.5 Note on the sequence of corrections

This is the fifth revision of the diagnosis, and the second reversal:

1. "the target is unpredictable" (E6) -> corrected by E8;
2. "predictable but unlearned, with a generalisation gap" -> corrected by E10;
3. "no gap; pure underfitting; data will not help" -> corrected by E13;
4. current: "undertrained AND generalisation-limited; fitting is solved by
   training longer, and it buys nothing."

Each correction came from measuring something the previous conclusion assumed.
The current reading should be held with the same provisionality.
