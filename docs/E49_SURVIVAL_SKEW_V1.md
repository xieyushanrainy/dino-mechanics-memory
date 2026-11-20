# E49 — the gradient-survival ranking was a norm-skew artefact

Written 2026-10-05, before any training run depended on it. This retracts the
*selection argument* of `E48`, not the term it selected.

## 1. What E48 claimed, and what was wrong with it

E48 replaced E36's pairwise-cosine consensus measure with gradient **survival**,
`‖mean gradient‖ / mean‖gradient‖`, on the grounds that survival is what actually
decides whether a minibatch cancels. That part stands. What does not stand is
using it to rank candidate loss terms, because survival is not scale-invariant:
if one episode's gradient is far larger than the rest, the mean gradient is
essentially that one episode, and survival rises toward 1 with no agreement
between episodes at all.

Measured on the arm-A trunk, 20 validation episodes, the same gradients scored
two ways — raw, and with each episode's gradient normalised to unit length
first, which is the version that asks only whether the **directions** agree:

| signal | survival, raw | vs random | survival, unit | vs random |
|---|---|---|---|---|
| main loss | 0.386 | 1.73× | **0.365** | **1.63×** |
| magnitude | 0.658 | **2.94×** | **0.263** | **1.17×** |

Raw, the magnitude term looks 1.70× better than the main loss. Normalised, it is
**worse** — and the main loss is the only one of the two known to train.

The cause is visible directly in the norms:

| signal | median ‖g‖ | max ‖g‖ | max/median | largest episode's share |
|---|---|---|---|---|
| main loss | 11.26 | 19.57 | **1.7×** | 7.3% |
| magnitude | 2.98 | 95.89 | **32.2×** | **27.8%** |

One episode in twenty carries 27.8% of the magnitude term's total gradient norm.
That is what the 2.94× was measuring.

## 2. The raw statistic is also unstable across subsets

E48 reported the main loss at 0.206 survival, **0.99×** the random baseline, on
23 resting episodes. The same quantity on the same checkpoint over 20 unfiltered
episodes here is 0.386, **1.73×**. A statistic that moves by that much between
two samples of one validation pool cannot rank four candidate terms.

So both measures tried so far have failed for different reasons: the pairwise
cosine is too noisy at this sample size (the main loss came out +0.060 in E36 and
+0.002 in E48), and raw survival is confounded by scale. The one form with
neither defect is unit-normalised survival, and under it the ordering is the
plain one — the loss that trains has the most direction agreement.

## 3. What this does and does not change

**Does not change: the case for the magnitude term.** That case was never the
gradient statistic; it is E39's measurement that the trunk turns only 46.9% as
far as the truth at the final frame, over-predicting small turns 1.308× and
under-predicting large ones 0.345×. Conditional-mean shrinkage is systematic, so
it is correctable, and a term that matches turn magnitude attacks it directly.
That argument is untouched. E48's ranking should simply never have been cited in
support of it.

**Does not change: the stage-2 retraction.** E48's conclusion that the consensus
argument had no discriminating power survives, and for a better reason than E48
gave: not "the main loss scores at chance too" (an unstable number), but "neither
statistic is measuring what it was read as measuring". The stage-2 null still has
no established mechanism, and a weight sweep is still back on the table.

**Does change: the magnitude term cannot be trained in the form E48 measured.**
A 32× spread in per-episode gradient norm is a conditioning problem, not a
curiosity. At `--magnitude-weight 2` the term's gradient ran 10.6× the main
loss's on one episode and 0.00× on another, and this trainer takes one episode
per step, so the effective learning rate on the magnitude objective would have
varied by ~1000× from step to step. A run like that returns a null or a blow-up
for reasons that have nothing to do with whether matching turn magnitude helps.

## 4. The fix, and why it is the house convention

The cause is the parameterisation. `turn_surrogate` is `3 − trace(R) = 2(1−cos θ)`,
chosen because it is smooth where `arccos` is not, and the loss squared its
difference — making the penalty roughly **quartic** in the angle error, which is
why a handful of large-turn episodes dominate.

`two_pass_physical_loss` already solved this problem for every one of its own
terms: normalise to O(1) (`/radius`, `/pi`) and pass the result through a smooth
L1. `--magnitude-form huber` does exactly that — divides the surrogate by its
range of 4 and applies `smooth_l1` at β = 0.1, so large turns still pull hardest
but cannot swamp a step. `--magnitude-form squared` keeps the original, solely so
E48's numbers reproduce.

## 5. Conditioning after the fix

Both forms on the same 12 episodes, each term's gradient norm expressed as a
ratio to the main loss's on that same episode:

| | squared | huber |
|---|---|---|
| median ratio to the main loss | 0.232 | 0.043 |
| **worst episode's ratio** | **5.29** | **0.40** |
| max/median of that ratio | 22.8× | **9.5×** |
| largest episode's share of total norm | 34.0% | **25.8%** |
| direction agreement (unit survival) | 1.22× chance | 1.21× chance |

The worst case is what mattered and it fell 13×: no single episode can now ask
for a step several times larger than the main loss does. The remaining 9.5×
spread is **not** a defect — episode 8 turns as far as the truth already
(ratio 1.09), so a term that reports almost no gradient there is correct. What
was wrong with `squared` was never that it varied, but that it varied
*quartically in the angle error*, which is an artefact of the parameterisation
rather than a property of the data.

Note the last row: the two forms agree in direction to the same degree, 1.21×
versus 1.22× chance. Huber changes nothing about which way the term points; it
only stops a few episodes from setting the step size. Both remain below the main
loss's 1.63× from §1 — which is the honest state of the gradient-statistics
question, and the reason §3 rests the case on E39 instead.

### The weight follows from this table

At weight 1 the huber term carries a median 0.043× of the main loss's gradient,
so **weight 8** puts it at roughly a third — a strong auxiliary that does not
take over. The worst episode reaches ~3.2×, which is safe here only because the
trainer clips the total gradient to norm 1.0 at every step: with clipping, a
weight controls the term's share of the step *direction*, and cannot produce a
blow-up. (The main loss's own norm is ~13, so every step was already clipped;
this is worth knowing before reading any weight as a learning rate.)

## 6. Reproduction

Both halves — the skew finding and the per-form conditioning with its weight
calibration — are one probe:

```
PYTHONPATH=src:. python -m \
  experiments.rotation_rigid_prior_twopass_v1.probes.e49_survival_skew \
  --episodes 20 --forms squared,huber --share 0.4
# -> runs/plan_v3/e49_survival_skew.json
```

It loads `runs/plan_v3/seed_armA.pt`, the arm-A trunk at step 24750, which is
also the shared initialisation of the paired training arms, so the conditioning
it reports is the conditioning those arms actually started from. CPU only, about
25 s per episode per signal.

The §1 and §5 tables were measured over 20 and 12 episodes respectively, before
the probe was consolidated; re-running the command above reproduces both from one
pass, and the §5 weight calibration is what set `--magnitude-weight 8`.

## 7. What was done with it

`--magnitude-form huber` is now the default, `squared` is kept behind the flag,
and `mixture_metrics` reports a **turn ratio** (predicted turn / true turn) next
to the error at every checkpoint — because shrinking predictions lowers error and
drama together, and the curve could not previously tell those apart. The paired
arms are seeded from one trunk (`runs/plan_v3/checkpoints/`, step 0, lr 3.125e-5,
same Adam moments) so the comparison measures the term and not the start.

### How to read that A/B, including the way it can fool you

The term constrains **magnitude only**, so there is a degenerate way to satisfy
it: turn as far as the truth does, about the wrong axis. That would raise the
turn ratio toward 1.0 while leaving the error flat or worse, and it is the most
likely way for this to fail. The two columns together are what distinguish the
outcomes, which is the whole reason the turn ratio was added to the curve:

| error | turn ratio | reading |
|---|---|---|
| down | up | the shrinkage was the error; the term works |
| flat | **up** | **magnitude matched on the wrong axis — the degenerate fit** |
| down | flat | something else improved; the term is not why |
| up | up | the term is overweighted, or fighting the main loss |

A null on both columns means weight 8 is too small to matter, and the next step
is a sweep rather than abandoning the term.
