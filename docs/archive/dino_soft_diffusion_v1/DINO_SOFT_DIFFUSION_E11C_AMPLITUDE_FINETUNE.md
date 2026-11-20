# E11c: amplitude-preserving coupled fine-tune

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-16
- Verification Status: VERIFIED on the UID-disjoint validation split
- Version Label: E11c

## Question

Can direct soft-deformation amplitude supervision repair E11b's conservative
samples without losing its direction, RMSE, contact, or rigid gains?

## Method

E11c resumes the selected E11b checkpoint at a lower learning rate.  It keeps
all joint path/contact/latent diffusion losses, doubles the direction weight,
raises point reconstruction weight tenfold, and adds a log-amplitude matching
loss on soft episodes.  No inference input or sampling rule changes.

The main run trained 1,250 steps and selected step 750 by the registered
amplitude-aware denoising objective.  Full reverse audits were also run for
steps 250 and 500 to test whether an earlier tradeoff was preferable.

## Result

| Four-sample full reverse validation | E11b | E11c step 250 | E11c step 500 | E11c selected |
|---|---:|---:|---:|---:|---:|
| Soft first direction | **0.054** | 0.038 | 0.035 | 0.037 |
| Soft best-of-4 direction | **0.118** | 0.107 | 0.110 | 0.106 |
| Soft first RMSE / radius | **0.01663** | 0.01819 | 0.01853 | 0.01821 |
| Soft amplitude / radius | 0.00631 | 0.00950 | **0.01001** | 0.00943 |
| Rigid false deformation / radius | 0.00075 | 0.00066 | **0.00062** | 0.00065 |
| Contact F1 | 0.917 | 0.919 | **0.926** | 0.922 |

## Interpretation and decision

Amplitude is learnable, but this objective trades spatial phase for magnitude.
The regression appears by step 250, so it is not an overtraining artifact.
Contact and rigid metrics remain strong, but none of the audited checkpoints
preserves E11b's direction or RMSE.

Reject E11c as the selected model.  Retain E11b.  The next controlled test is
to rank E11b's coupled samples with the E11a observation-conditioned ranker
design; this uses diversity already present in E11b rather than forcing every
sample toward a larger average deformation.

Artifacts:

- `runs/dino_soft_diffusion_v1/E11c_amplitude_finetune.json`
- `runs/dino_soft_diffusion_v1/E11c_step250_audit.json`
- `runs/dino_soft_diffusion_v1/E11c_step500_audit.json`
