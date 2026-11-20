# E15 / R2a results — the plateau is an objective problem, not a capacity problem

**Date:** 2026-09-09
**Run:** `runs/e15_mixture_head_v1` (MPS, seed 42, 200 rigid episodes, 25 passes each)
**Sealed test used:** no — train and validation splits only

---

## Result

| K | spread | committed | best-of-K | fit | params |
|---|---|---|---|---|---|
| 1 | 0.00 | 45.72 | 45.72 | 43.84 | 1,324,506 |
| 5 | 40.72 | 46.72 | **35.57** | 51.79 | 1,326,570 |

Best-of-5 is **10.15° below the single-head control** — 37% of the addressable
gap between the plateau and E8's 18.6° irreducible floor. This is the largest
single improvement any intervention in this project has produced. For scale,
every earlier attempt moved validation by less than 1°, and 4× capacity moved it
the wrong way.

Capacity is not the explanation: the two arms differ by **2,064 parameters**
(0.16%), because the K heads share the body MLP and split only the two output
projections.

## The null control, and a prediction I got wrong

min-over-K is a biased statistic — keep the luckiest of five scattered guesses
and you beat one guess even having learned nothing. I expected that bias to
account for the whole gain, and reasoned from a rough 1-D argument that random
jitter at 40° spread should recover most of it.

That was wrong, and the direction of the error matters. `e15_null_control.py`
takes the trained single-head model, perturbs its one pose K ways at a fixed
magnitude, and takes the min:

| jitter | spread | best-of-5 | vs single head |
|---|---|---|---|
| 0° | 0.08 | 45.91 | +0.00 |
| 20° | 26.58 | 50.58 | −4.67 |
| 30° | **39.79** | **55.45** | −9.54 |
| 40° | 52.87 | 61.45 | −15.55 |
| 50° | 65.94 | 67.74 | −21.83 |

Random diversity is **strictly harmful**, monotonically. At the spread the
mixture actually reached (40.72), jitter costs 9.54° rather than buying
anything. The mixture sits **19.88° below the null**.

The 1-D intuition fails because SO(3) has three rotational degrees of freedom:
a random rotation almost never points along the error direction, so magnitudes
compose rather than cancel, and taking the best of five still adds error. The
order-statistics artefact does not exist in this geometry.

**The 10.15° gain is learned structure.**

## What this does and does not establish

Established: the single head is averaging over something it should not be, and
the plateau is a property of the **objective**, not of capacity, optimisation, or
the metric. Two independent facts support this:

- The committed pose (chordal mean of the five heads) lands at 46.72° — a degree
  *worse* than the control. Averaging the five good answers reproduces the
  plateau exactly. That is the mean-collapse signature stated as directly as the
  data can state it.
- Training fit got *worse* (51.79 vs 43.84) while validation best-of-K improved
  by 10°. The mixture is not fitting harder; it is fitting differently.

**Not established, and this is the important caveat.** Winner-take-all selects a
head per *episode*, so the heads could be specialising on episode *types* rather
than on modes of `p(y | x)` at a fixed `x`. Two readings:

  (a) genuine outcome stochasticity — the same initial condition can topple
      several ways, and a point estimate must average them. Needs a generative
      head (R2b).
  (b) input-dependent behaviour a single head cannot route — deterministic given
      `x`, but the model lacks the conditioning to separate cases. Needs better
      conditioning, not a generative model.

E8's measured 18.6° irreducible spread argues for (a), and E11's finding that 4×
capacity made things worse argues against (b). But **this experiment does not
separate them**, and the fix differs between them.

## The next test, and it is cheap

Check whether the winning head index is consistent across repeated rollouts of
the *same* object under the *same* initial condition.

- different rollouts of one object select **different** heads → genuine
  multimodality → (a) → build R2b
- one object always selects the **same** head → episode-type specialisation →
  (b) → conditioning, not diffusion

This is a read-off from the trained K=5 checkpoint plus the rollout structure
already in the dataset. It should be done before any generative work starts.

## Caveats on the run itself

- One seed, one K, 200 of 1584 rigid episodes. The lab launcher
  (`probes/lab/run_mixture_head.csh`) runs the full pool with K ∈ {1,3,5,8}; a
  dose-response in K would be much stronger evidence than this single point.
- Both K=5 curves were **still falling** at the step cap, so 35.57° is an upper
  bound on what this configuration reaches.
- The control settled at 45.72°, slightly above the historical 43–45° band, as
  expected for 200 episodes rather than the full pool. Comparisons here are
  within-run and do not depend on matching that band.

## Reproduction

```
# both arms
python -m experiments.rotation_rigid_prior_twopass_v1.probes.e15_mixture_head \
  --dataset new_datasets --manifest data/manifests/rigid_multiboundary_v2.json \
  --config experiments/rotation_rigid_prior_twopass_v1/config.json \
  --output runs/e15_mixture_head_v1/results.json \
  --device mps --seed 42 --heads 1,5 --episodes 200 --passes-per-episode 25 \
  --validation-episodes 64 --curve-episodes 64

# the null curve (requires the SINGLE-head checkpoint)
python -m experiments.rotation_rigid_prior_twopass_v1.probes.e15_null_control \
  ... --checkpoint runs/e15_mixture_head_v1/checkpoints/resume_K1_N200.pt \
  --output runs/e15_mixture_head_v1/null_control.json --heads 5

# verdict
python experiments/rotation_rigid_prior_twopass_v1/probes/lab/summarise_mixture_head.py \
  runs/e15_mixture_head_v1/results.json --null runs/e15_mixture_head_v1/null_control.json
```

A note on MPS: `linalg_svd` falls back to CPU and torch warns that its autograd
kernel is unregistered. Gradients were compared against CPU before this run —
cosine similarity 0.9999945, max abs difference 5e-6 on a gradient of norm
0.0148. The warning is spurious and the earlier probe record is unaffected.
