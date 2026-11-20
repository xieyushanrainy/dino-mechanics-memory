# E1b: DINO soft path with rigid C1 distillation

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Change

E1b starts from E1 step 2,000 and adds a rigid-example distillation loss: for
rigid training rollouts, the complete denoised path is encouraged to remain
close to frozen C1 under the same noisy input.  The material cohort is used to
form this training loss only.  It is not an input and creates no inference-time
branch, threshold, or material gate.

The model still has one shared DINO-conditioned residual for every object.

## Result

Step 500 was selected; steps 1,000 and 1,500 did not improve the validation
objective.

| Matched null-plan validation metric | Frozen C1 | E1b | Shuffled DINO |
|---|---:|---:|---:|
| Soft first-sample rebound / radius | 0.147 | **0.358** | 0.252 |
| Soft target rebound / radius | 0.340 | 0.340 | 0.340 |
| Soft best-of-4 rebound error / radius | 0.258 | **0.155** | 0.243 |
| Rigid rotation error | 51.89 deg | **51.87 deg** | 53.10 deg |
| Rigid COM RMSE / radius | 0.461 | **0.458** | 0.464 |
| Rigid C1 denoised-token deviation | 0 | 0.0036 | 0.0204 |

E1b resolves E1's rigid regression while retaining the learned soft rebound.
The shuffled-DINO control again degrades the effect, confirming that the
network consumes the appearance condition rather than learning one unconditional
soft correction.

The remaining path limitation is soft rotation/COM accuracy: soft rotation is
56.60 degrees versus 49.70 for the frozen C1 prior, and soft COM RMSE is 0.686
radii versus 0.631.  Rebound behavior improves, but exact future matching is
still multimodal and the arbitrary first sample is not expected to match the
recorded rollout.  E2 will add non-rigid point motion while retaining E1b as the
protected path initialization.

Test remained sealed.
