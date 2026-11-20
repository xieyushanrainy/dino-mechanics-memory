# E11a: observation-aligned coupled candidate ranking

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run and validate
- Origin Date: 2026-10-16
- Verification Status: VERIFIED on the UID-disjoint validation split
- Version Label: E11a

## Question

Can observed DINO evidence select a coherent path/contact/deformation sample
that better matches the realized soft-body mode, without oracle information at
inference?

## Controlled design

E11a generates eight training and sixteen validation candidates per episode
with the same deployable stack: E1b path diffusion, sampled-pose contact, E10e
deformation-latent diffusion, and the E10a2 graph decoder.  It then trains three
otherwise identical temporal rankers:

1. candidate path, contact, latent, and deformation summaries only;
2. candidate features plus the global observed DINO descriptor;
3. global DINO plus pointwise DINO pooled at each candidate contact patch.

Recorded deformation is used only to form the training ranking target and the
validation metrics.  It is never a ranker input.  Material labels, recorded
contact, and future trajectories are not used at inference.  The sealed test
split remains untouched.

## Result

| Validation selection, 16 candidates | First | Candidate-only | Global DINO | Contact-local DINO | Oracle best |
|---|---:|---:|---:|---:|---:|
| Soft direction cosine | 0.043 | 0.054 | **0.062** | 0.059 | 0.144 |
| Soft RMSE / radius | 0.01634 | **0.01622** | 0.01644 | 0.01654 | 0.01477 |
| Soft amplitude / radius | 0.00805 | 0.00792 | 0.00845 | **0.00860** | -- |
| Rigid false deformation / radius | 0.00120 | **0.00053** | 0.00056 | 0.00056 | -- |

The candidate-only and global-DINO heads both find a deployable selection
signal.  Global DINO improves direction by 45% relative to the first sample.
The candidate-only head also slightly improves RMSE and halves rigid leakage.

Contact-local DINO does not beat global DINO.  It raises deformation amplitude
but worsens spatial RMSE, indicating that the local descriptor carries material
response strength more clearly than the precise realized deformation phase.

## Decision

Retain E11a global DINO as the best direction ranker and the candidate-only
head as the conservative spatial/rigid ranker.  E11a is a partial success, not
a solution to mode selection: it closes about 19% of the direction gap from a
random first sample to oracle best-of-16.

Proceed to a shared path/contact/deformation diffusion state.  The next model
must let contact and deformation influence path generation during every reverse
step, while retaining E1b as a protected path prior.  More local-DINO pooling
without coupled generation is not justified by this result.

Artifacts:

- `runs/dino_soft_diffusion_v1/E11a_coupled_ranker.json`
- `runs/dino_soft_diffusion_v1/E11a_coupled_ranker_candidate_best.pt`
- `runs/dino_soft_diffusion_v1/E11a_coupled_ranker_global_best.pt`
- `runs/dino_soft_diffusion_v1/E11a_coupled_ranker_local_best.pt`
- `runs/dino_soft_diffusion_v1/E11a_candidates.pt`
