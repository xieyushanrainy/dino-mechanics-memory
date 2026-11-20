# E4: clean-path-conditioned deformation

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Change

E4 replaces the noisy path supplied to the point deformation branch with the
path denoiser's current clean estimate at every reverse step.  It resumes E2,
retains high-noise sampling, and changes no loss weights or target
representation.

## Result

Step 500 was selected.  On the complete four-sample validation audit:

| Metric | E3 | E4 |
|---|---:|---:|
| Soft first deformation RMSE / radius | **0.01868** | 0.01905 |
| Soft best-of-4 deformation RMSE / radius | 0.01821 | 0.01853 |
| Soft first direction cosine | 0.039 | **0.041** |
| Soft best-of-4 direction cosine | 0.053 | **0.055** |
| Soft amplitude / radius | 0.01048 | **0.01113** |
| Rigid false deformation / radius | **0.00104** | 0.00107 |
| Soft rebound / radius | 0.359 | 0.359 |
| Penetrating point-frames | **0.019%** | 0.022% |

Clean path tokens give a very small direction and amplitude gain, but do not
solve spatial deformation coherence.  The result rules out noisy latent path
conditioning as the sole bottleneck.

## Next change

Latent path tokens still require the point decoder to infer physical contact
geometry indirectly.  The next experiment will decode the current clean pose
inside every diffusion step and supply each point's predicted floor gap,
approach velocity, and contact proximity to the shared point denoiser.  The
conversion from clean pose to geometry is deterministic; the deformation
prediction remains learned and stochastic.

Test remained sealed.
