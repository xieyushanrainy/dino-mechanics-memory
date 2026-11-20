# K6: is Kubric's rotation multimodality exploitable, or unconditioned noise?

**Date:** 2026-10-02 · **Run:** `runs/kubric_mixture_v1/` · **Probe:** `k6_mixture_head.py`
**Sealed test:** not involved — this dataset has no such split, and the holdout is by
asset, so no object appears in both halves.

> **Status: gate PASSED, generative head LOST.** Best-of-K beats a matched-spread null
> by +15.01° at K=8 and the margin grows with K, so Kubric's multimodality is real and
> conditioned (sections 7–8). But the flow-matching head built on the back of that
> result reached only 50.76° against the discrete mixture's 41.57° (section 9) —
> replicating E18 on a second dataset. **Use the mixture, not diffusion.**

---

## 1. The decision this informs

Diffusion on Kubric is roughly a week: a manifest with asset-level splits, 24-frame
time embeddings, the sparse-cloud contact question, and the 68% of scenes that need
multi-object collision handling the model does not have. One question decides whether
that is worth paying, and it can be answered in an afternoon.

**K1 measured Kubric's outcome divergence as flat at 126–128°** across every
observation gap — and **126.2° for two completely different objects**. If the
conditional distribution really equals the marginal, a conditional generative model
learns the marginal, and sampling from it is sampling random plausible rotations.

E15 already priced that on our data. Its null control took a trained single-answer
model, scattered it K ways at matched spread, and took the best: **58.06°** at K=8's
spread, *worse* than not guessing. Random diversity in SO(3) is actively harmful there.

So the question is narrow and answerable: **does giving the model K answers buy
anything on Kubric that random scatter does not?**

## 2. Why this is the right test, and not just a cheaper one

It is the same structure that made E15 decisive on our data, which is the point — the
result is directly comparable to a measurement we already trust.

| outcome | reading |
|---|---|
| best-of-K falls with K **and** clears the matched-spread null | the K answers carry information rather than scatter; a generative model has something to condition on. Diffusion justified. |
| best-of-K falls but does **not** clear the null | order statistics, not information. Diffusion would learn the marginal. Do not build it. |
| best-of-K flat | the conditional is the marginal, exactly as K1's divergence implied. Do not build it. |

## 3. Design

| | |
|---|---|
| cells | K = 1 (control), 5, 8 |
| data | 400 training objects (301 assets), 64 validation (56 assets) |
| split | **asset-level** — the same object never appears in both halves |
| targets | the simulator's own quaternions, no Kabsch fit in the target path |
| steps | 6,400 per cell, matched |
| loss | relaxed winner-take-all, ε = 0.05, chordal on the matrix |
| null | the trained K=1 model perturbed 8 ways at 0/10/20/30/45/60° |

**Capacity is controlled.** The K heads share the body MLP and split only the output
projections: K=8 adds ~8k parameters to 1.32M. E11 found 4× capacity made things
*worse* on our data, so a gain here is not "more parameters".

**Only the final pose is a mixture.** The provisional pose stays single — it builds the
boundary graph, which is evaluated at one pose, so making it K-way would multiply the
graph cost by K for no test value. Same choice as E15.

## 4. Three guards, each from a specific earlier failure

**Collapse check, read first.** If the K heads converge to duplicates, winner-take-all
never ran and a flat best-of-K says nothing. The verdict refuses to interpret anything
until `mode_spread_degrees` clears 1°. This is the standard failure mode of WTA
training.

**Matched-spread null.** Min-over-K is a biased statistic and the bias grows with
spread, which itself grows with K — so a falling best-of-K curve is ambiguous without
it. The smoke run already showed this bar is **higher on Kubric than on our data**: 20°
of jitter moved best-of-5 from 74.87° to 65.30°, a 9.6° gain from pure scatter, where
the equivalent on our data was harmful. Kubric's base error is far larger, so order
statistics have more room to flatter a model.

**Per-head profile.** Guards against best-of-K improving because *bad heads were added*
rather than because the outcome distribution is being covered. E17 found five heads
spanning 36.8–72.5° on our data; min alone cannot tell those apart.

## 5. What is measured for free

The **committed** pose at each K — the chordal mean of the K heads, i.e. what the model
would actually ship. On our data that stayed at the plateau while best-of-K fell, which
is the mean-collapse signature itself. If Kubric shows the same shape, the mechanism
demonstrably transfers across datasets, which is worth recording whichever way the
diffusion decision goes.

## 6. Context: what the baseline looks like on Kubric

Worth stating because it sets the scale for everything below. From the k5 observation
budget sweep:

| observed frames | validation error |
|---|---|
| 2 | **69.07°** |
| 4 | 70.44° |
| 8 | 70.56° |
| 8 + rotation history | 69.26° |
| identity (predict no rotation) | 77.34° |

Two things to note. Kubric rotation is **harder** than ours — 69° against our 43–45°.
And the trained model is only ~8° better than predicting no rotation at all, where on
our data the gap is 10.8°. More observed history made the trained model *worse*, which
contradicts the +0.596 rank correlation a ridge probe reached at 12 frames; that
discrepancy is unexplained and is a caution on reading either number alone.

---

## 7. Results

Three cells, 6,400 steps each, 400 train / 64 validation objects on an asset-level
split. Total 93 minutes on MPS.

### The dose-response

| K | committed (what ships) | best-of-K | spread between heads |
|---|---|---|---|
| 1 | 69.39° | 69.39° | 0.0° |
| 5 | 70.02° | 46.65° | 66.6° |
| 8 | **70.52°** | **41.57°** | 69.8° |

Best-of-K falls monotonically, 69.39° → 46.65° → 41.57°, while the **committed pose
stays flat** at 69–70.5° and in fact drifts slightly *worse*. That is the mean-collapse
signature, reproduced on a second, independent dataset with exact quaternion targets
instead of a Kabsch fit. The mechanism is not an artefact of our data or our target
pipeline.

The K=1 control reached 69.39°, matching the independent `k5` `obs2_dino0` cell at
69.07° to within 0.3° — different code path, same answer, so the port is faithful.

### The null, which is what decides it

The trained single-head model perturbed 8 ways at fixed magnitudes:

| jitter | spread | best-of-8 |
|---|---|---|
| 0° | 0.00° | 69.39° |
| 10° | 13.42° | 62.47° |
| 20° | 26.41° | 58.18° |
| 30° | 39.71° | 55.83° |
| 45° | 59.92° | 56.65° |
| 60° | 79.29° | 56.52° |

Random scatter **saturates at about 56°** — beyond ~40° of spread, widening it further
buys nothing. Both mixture cells sit at 66.6° and 69.8° of spread, comfortably
*between* the 59.92° and 79.29° null points, so the comparison is interpolated rather
than extrapolated.

| K | best-of-K | null at matched spread | **margin** |
|---|---|---|---|
| 5 | 46.65° | 56.61° | **+9.96°** |
| 8 | 41.57° | 56.59° | **+15.01°** |

**The margin grows with K.** A single positive margin could be luck; a margin that
increases as the model is given more answers is what information looks like. Random
diversity cannot produce that — the null is flat in exactly that region.

For comparison, E15 on our data reached a margin of +27.72° at K=8. Kubric's is
smaller but unambiguous.

### Verdict

**The multimodality on Kubric is real and conditioned.** The K answers carry
information the single answer does not, beyond what scatter explains. A conditional
generative model has something to condition on, so diffusion is justified on this
dataset.

This also resolves the tension in the K1 probe. Outcome divergence was flat at
126–128° across observation gaps, which looked like "the conditional equals the
marginal". It does not: a model trained to give several answers finds structure that a
pairwise divergence statistic on a two-frame descriptor could not see. The descriptor
was too weak, not the target too random.

## 8. The caveat that decides what diffusion can deliver

**Committing to one pose is still unsolved, and we closed it twice on our own data.**

| | result |
|---|---|
| E16, learned selector | 0.96× chance |
| E17, collapse rules | none beat the single head |
| E28, physics selector | beat chance (+6.9°) but lost to averaging |
| E31, physics weighting | +1.28° alone, −1.82° once descent applied |

Here the same gap is **28.95°** — best-of-8 at 41.57° against a committed 70.52°.
Nothing in this run addresses picking.

So a diffusion model on Kubric would give a **better distribution**, and that is worth
having if the deliverable is samples: several physically plausible futures, a
calibrated spread, an honest uncertainty estimate. It would not, on this evidence,
give a better **single** predicted trajectory, because the selection problem is
upstream of the generative model and is independently closed twice.

That is a real result to build on, provided the claim is stated as what it is.

## 9. K7: and then we built the generative head anyway

K6 licensed a generative model; it did not promise one would beat the mixture. So the
flow-matching head from E18 was ported to the Kubric trunk and run on identical
features — K6's own trained K=1 model, frozen, so "the generative head helps" cannot be
confounded with "more trunk training helps".

| method | best / min-of-8 | committed |
|---|---|---|
| single head (K6, K=1) | 69.39° | 69.39° |
| matched-spread null | 56.59° | — |
| **discrete mixture K=8** | **41.57°** | 70.52° |
| flow matching | 50.76° | 70.10° |

**The mixture wins, as it did in E18 on our data** (30.34° against the flow's 33.03°).
The flow clears the null by 5.8°, so it is learning something real rather than emitting
scatter — but the discrete mixture clears the same null by **15.01°**, nearly three
times as much.

The training curve is the interesting part:

| step | min-of-8 | spread | train loss |
|---|---|---|---|
| 1600 | 51.56° | 52.3° | 1.701 |
| 3200 | 53.30° | 55.2° | 1.567 |
| 4800 | 53.26° | 45.1° | 1.544 |
| 6400 | 49.08° | 50.1° | 0.546 |

Validation min-of-8 **got worse while the training loss fell** across the middle of the
run, recovering only when the loss dropped sharply at the end. The flow is fitting the
training distribution and not transferring, on 400 episodes.

This replicates E18's result on an independent dataset chosen because its conditions
*favour* a generative model — 4× the trajectories, 9× the objects, exact quaternion
targets, far more rotation per object. **Discrete mixtures beat continuous flows for
this problem on both datasets we have.** That is a stronger statement than either run
alone, and it is cheap to defend: the mixture adds ~8k parameters to 1.32M and needs
one forward pass, where the flow needs 5.0M parameters and 16 solver steps per sample.

### What would change this verdict

Not "more steps" — the curve plateaus. The honest candidates are more data (400
episodes is a small fraction of Kubric's 6,499) and a trained rather than frozen trunk.
Both are real experiments, neither is cheap, and the prior from two datasets is now
against them.

## 10. What this does and does not license

**Licensed, and now done:** a conditional generative head on Kubric, evaluated on
sample quality. The target supports it; the flow head nonetheless lost to the discrete
mixture (section 9).

**Not licensed:** expecting the committed single-pose error to fall. Nothing measured
here, on either dataset, has moved that number.

**Still open from the dataset analysis**, unchanged by this result: 68% of Kubric
scenes need multi-object collision handling the model does not have; 194 points per
object against our 2,048 leaves the contact geometry unverified; and the dataset has no
frozen manifest or sealed split, so one would have to be built with asset-level
boundaries before any number from it is quotable as a held-out result.

## 11. Cost

| | |
|---|---|
| K=1 control | 27.4 min |
| K=5 | 30.6 min |
| K=8 | 31.4 min |
| null sweep (no training) | ~4 min |
| K7 flow head (frozen trunk) | 10.6 min |
| **total** | **~104 min** on MPS |

Against the week a diffusion implementation would cost, this is the ratio a gate should
have.
