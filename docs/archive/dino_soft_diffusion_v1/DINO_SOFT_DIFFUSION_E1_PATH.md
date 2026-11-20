# E1: protected C1 path diffusion with direct DINO

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Architecture tested

E1 freezes the complete C1 path generator and adds one zero-initialized
temporal residual denoiser.  The residual receives:

- the same noisy six-channel COM/rotation trajectory used by C1;
- the frozen GNN/contact condition;
- the floor/support condition; and
- a directly encoded, pooled DINO descriptor.

All rigid and soft examples use the same weights.  The model receives no
material label, no rigidity gate, and no deformation-bank retrieval.  Training
used all 976 balanced training rollouts; model selection used 208 validation
rollouts.  Test remained sealed.

## Result

The best checkpoint was step 2,000.  The later validation checks plateaued and
then regressed, so step 2,000 is retained.

Matched four-sample, null-support-plan validation results:

| Metric | Frozen C1 | E1 direct DINO | Shuffled DINO |
|---|---:|---:|---:|
| Soft first-sample rebound / radius | 0.147 | **0.345** | 0.260 |
| Soft target rebound / radius | 0.340 | 0.340 | 0.340 |
| Soft best-of-4 rebound error / radius | 0.258 | **0.171** | 0.221 |
| Rigid first-sample rebound / radius | 0.182 | **0.165** | 0.207 |
| Rigid rotation error | **51.89 deg** | 54.82 deg | 57.33 deg |
| Rigid COM RMSE / radius | **0.461** | 0.480 | 0.504 |
| Soft path denoising MSE | 1.000 | **0.666** | 0.752 |

The E1 residual learned to use DINO: it moved soft rebound from the rigid-like
0.147-radii regime to 0.345, almost exactly the 0.340 target average.  Shuffling
DINO weakened both rebound and denoising performance.  This is evidence that a
single diffusion path can learn material-dependent bounce without a discrete
gate.

E1 is a partial success rather than the final model.  Although the frozen C1
branch itself is unchanged, the learned residual modestly worsened rigid
rotation (2.93 degrees) and COM RMSE (0.019 radii).  The next controlled run
adds a rigid C1-distillation loss during training.  It remains one continuous
inference network; the constraint is a training loss, not an inference-time
route.

The evaluation deliberately used an unguided first draw rather than C1's
production consensus selector.  This isolates the learned distribution.  A
later deployment audit must restore the two-pass guide and material-appropriate
selection policy.
