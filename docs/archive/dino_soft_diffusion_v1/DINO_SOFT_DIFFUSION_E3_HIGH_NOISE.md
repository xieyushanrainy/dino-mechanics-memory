# E3: high-noise generative refinement

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Hypothesis

E2 looked coherent when denoising randomly noised targets but lost spatial
direction when sampled from the terminal noise state.  E3 therefore resumed
E2 and drew 60% of training updates from diffusion steps 20--29.  Checkpoint
selection used a dedicated step-29 validation objective.

## Result

Step 500 was selected.  Further updates did not improve the terminal-noise
objective.

| Full four-sample reverse audit | E2 | E3 |
|---|---:|---:|
| Soft first deformation RMSE / radius | 0.01939 | **0.01868** |
| Soft best-of-4 deformation RMSE / radius | 0.01873 | **0.01821** |
| Soft first direction cosine | 0.028 | **0.039** |
| Soft best-of-4 direction cosine | 0.043 | **0.053** |
| Soft deformation amplitude / radius | **0.01153** | 0.01048 |
| Rigid false deformation / radius | 0.00121 | **0.00104** |
| Soft rebound / radius | 0.328 | 0.359 |
| Target soft rebound / radius | 0.340 | 0.340 |
| Penetrating point-frames | 0.020% | **0.019%** |

High-noise training modestly improves spatial error and direction, but the
sampled direction remains weak and deformation amplitude falls.  This does not
resolve the generative deformation problem.

## Diagnosis and next change

At the first reverse step, the point deformation branch receives the *noisy*
six-channel path.  Although the path branch can already estimate a clean
trajectory from that state, its clean estimate is not supplied to the point
branch.  Thus the deformation decoder initially lacks meaningful impact and
contact timing.  E4 will feed the path branch's clean estimate into the point
denoiser at every reverse step.  This is a structural conditioning change, not
another loss-weight sweep.

Test remained sealed and no oracle material/contact inputs were used.
