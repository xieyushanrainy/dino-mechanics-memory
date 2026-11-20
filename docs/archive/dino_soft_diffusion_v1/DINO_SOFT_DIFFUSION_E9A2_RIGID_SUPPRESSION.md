# E9a2: rigid-suppressed explicit representation

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Change

E9a2 resumes E9a and adds a five-times auxiliary zero-deformation loss on
balanced rigid training examples.  Material labels remain training metadata;
they are not model inputs and do not create an inference branch.

## Result

| Validation metric | E9a | E9a2 step 1,000 | E8a reference |
|---|---:|---:|---:|
| Soft RMSE / radius | 0.00952 | **0.00929** | 0.00976 |
| Soft amplitude fraction | 0.825 | **0.895** | 0.856 |
| Soft direction cosine | 0.793 | **0.807** | 0.774 |
| Rigid false deformation / radius | 0.00293 | **0.00221** | 0.00050 |

## Decision

Rigid weighting improves both soft reconstruction and rigid leakage, so the
objectives are not intrinsically incompatible.  However, leakage remains more
than four times the E8a reference and is too high to authorize generative
diffusion.  E9a3 will test a stronger rigid loss before the representation is
accepted or rejected.

Checkpoint:
`runs/dino_soft_diffusion_v1/E9a2_rigid_suppressed_autoencoder_best.pt`
