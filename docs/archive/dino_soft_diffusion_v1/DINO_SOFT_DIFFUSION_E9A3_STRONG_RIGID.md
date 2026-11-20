# E9a3: strongly rigid-suppressed explicit representation

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Change

E9a3 resumes E9a2 with a 20-times rigid zero-deformation loss and a lower
learning rate.  Architecture and inference inputs are unchanged.

## Result

| Validation metric | E9a | E9a2 | E9a3 step 1,000 | E8a reference |
|---|---:|---:|---:|---:|
| Soft RMSE / radius | 0.00952 | 0.00929 | **0.00911** | 0.00976 |
| Soft amplitude fraction | 0.825 | **0.895** | 0.852 | 0.856 |
| Soft direction cosine | 0.793 | 0.807 | **0.809** | 0.774 |
| Rigid false deformation / radius | 0.00293 | 0.00221 | **0.00164** | 0.00050 |

## Decision

Strong supervision reduces leakage monotonically while preserving the soft
advantage, but does not reach the retained E8a rigid reference.  E9a3 is
accepted only as the decoder for an oracle-contact diffusion diagnostic.  A
predicted-contact/deployable experiment must still report rigid regression and
cannot be selected unless full reverse sampling materially improves over E7b.

Checkpoint:
`runs/dino_soft_diffusion_v1/E9a3_strong_rigid_autoencoder_best.pt`
