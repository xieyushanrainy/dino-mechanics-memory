# E11d: ranking jointly generated candidates

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-16
- Verification Status: VERIFIED on the UID-disjoint validation split
- Version Label: E11d

## Question

Can the E11a ranking design select a better future from E11b's improved jointly
generated path/contact/deformation candidates?

## Controlled design

The E11b checkpoint is frozen.  It generates eight training and sixteen
validation candidates per episode.  E11d repeats the three E11a ranker
ablations without changing any candidate:

1. candidate path, contact, deformation latent, and physical summaries;
2. candidate features plus global observed DINO;
3. global DINO plus contact-patch-pooled pointwise DINO.

Recorded future deformation is used only to train the ranking target and report
validation metrics.  All ranker inputs are available at inference.  There is
no material label, recorded contact, future trajectory, or projection.

## Result

| Validation selection, 16 E11b candidates | First | Candidate-only | Global DINO | Contact-local DINO | Oracle best |
|---|---:|---:|---:|---:|---:|
| Soft direction cosine | 0.055 | **0.088** | 0.080 | 0.079 | 0.167 |
| Soft RMSE / radius | **0.01674** | 0.01700 | 0.01721 | 0.01711 | 0.01580 |
| Soft amplitude / radius | 0.00655 | 0.00739 | **0.00751** | 0.00744 | -- |
| Rigid false deformation / radius | 0.00086 | 0.00060 | **0.00056** | **0.00056** | -- |

Candidate-only ranking improves direction by 60% relative to the first sample
and closes 30% of the gap from first sample to oracle best-of-16.  It also
raises amplitude and reduces rigid leakage, with a 1.5% RMSE cost.

Global and contact-local DINO do not improve direction.  This differs from
E11a on E10e candidates: E11b's shared generator already consumes global DINO
while jointly choosing path, contact, and deformation, so a second appearance
injection at ranking time is redundant and mildly overfits candidate strength.

## Decision

Select **E11b generation plus the E11d candidate-only ranker** as the winning
result of this probe.  Use sixteen coupled samples when selection quality is
more important than latency; raw E11b remains the one-sample option.

The selected inference stack is deployable under the project's definition:
it uses observed geometry/DINO, boundary inputs, generated candidates, and a
learned ranking score.  It uses no oracle future and applies no deterministic
physics correction or point projection.

The remaining limitation is under-amplitude.  E11c shows that directly forcing
larger amplitude destroys spatial direction, so future work should enlarge the
joint latent's mode capacity or use calibrated stochastic guidance rather than
mean-amplitude supervision.

Artifacts:

- `runs/dino_soft_diffusion_v1/E11d_candidates.pt`
- `runs/dino_soft_diffusion_v1/E11d_coupled_ranker.json`
- `runs/dino_soft_diffusion_v1/E11d_coupled_ranker_candidate_best.pt`
