# E2: joint path and point-deformation diffusion

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Architecture

E2 initializes its path branch from E1b and runs one coupled reverse process:

```text
noisy COM/rotation path ---------------------> protected E1b path denoiser
          |                                             |
          |                                             +--> clean path
          v                                             ^
noisy point deformation + canonical xyz + point DINO   |
          |                                             |
          +--> shared pointwise temporal denoiser ------+
                    |                         pooled shape feedback
                    +--> clean canonical deformation
```

The point denoiser shares weights across the 128 sampled points.  It consumes
point geometry and pointwise DINO directly.  It does not retrieve a template,
use a deformation bank, or receive a material-family input.  A separate global
DINO projection protects the pretrained E1b path conditioner from deformation
gradients.  The decoded deformed points receive a differentiable floor
penetration loss during training.

## Training result

The best balanced checkpoint was step 1,500; later checks plateaued.  On the
fixed noisy-target validation objective it achieved:

| Metric | E2 step 1,500 |
|---|---:|
| Soft deformation RMSE / radius | 0.01129 |
| Soft amplitude fraction | 0.536 |
| Soft direction cosine | 0.570 |
| Rigid false deformation / radius | 0.00071 |
| Penetrating sampled point-frames | 0.0020% |

This is materially better than the historical bank/oracle checkpoint's
reported 0.383 amplitude fraction and 0.234 direction cosine, although the
models use different point sampling and the comparison is therefore
indicative rather than exact.

## End-to-end reverse-diffusion audit

The decisive audit sampled four trajectories for every one of the 208
UID-disjoint validation rollouts, from near-pure noise with a null support
plan.  No material or contact oracle was used.

| Sampled metric | Result |
|---|---:|
| Soft deformation amplitude / radius | 0.01153 |
| Soft target amplitude / radius | 0.01555 |
| Soft first-sample deformation RMSE / radius | 0.01939 |
| Soft best-of-4 deformation RMSE / radius | 0.01873 |
| Soft first-sample direction cosine | **0.028** |
| Soft best-of-4 direction cosine | **0.043** |
| Rigid false deformation / radius | 0.00121 |
| Soft rebound / radius | 0.328 (target 0.340) |
| Penetrating point-frames | 0.020% |

E2 successfully learns *whether and how much* to deform, retains soft rebound,
and leaves rigid objects almost undeformed.  It does not yet generate a
spatially coherent deformation direction from the highest-noise starting
state.  The ordinary validation metric was optimistic because it averages all
noise levels, most of which reveal substantially more of the target than the
first reverse step.

## Decision

Retain E2 as evidence that a bank-free unified model can learn material choice,
bounce, and deformation magnitude.  Do not promote it as the final deformation
generator.  E3 will oversample the high-noise diffusion regime, select by a
terminal-noise validation metric, and re-audit complete reverse samples.

Test remained sealed.
