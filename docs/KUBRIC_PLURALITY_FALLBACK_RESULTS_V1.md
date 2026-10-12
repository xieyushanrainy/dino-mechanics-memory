# Kubric plurality fallback v1 — results

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-10-12
- Verification Status: VERIFIED
- Version Label: kubric_plurality_fallback_v1
- Sealed Test Used: no

## Experiment

The deployed shared-support model was evaluated on all 1,193 asset-disjoint
Kubric validation episodes with seed 1042, 16 samples, nearest generated stable
face, kinematic rest onset and a four-vote approval threshold.

For a rejected episode with one to three rest proposals, samples vote on a
`(support face, rest-onset quartile)` hypothesis.  The largest cluster wins and
the lowest physics-score sample inside it is selected.  Tied clusters use their
lowest physics score.  If no sample predicts rest, the globally lowest-score
sample is selected instead of sample zero.

## Counts

| Outcome | Episodes | Share of validation | Share of rejected |
|---|---:|---:|---:|
| approved (at least four rest votes) | 540 | 45.26% | — |
| plurality fallback (one to three rest votes) | 186 | 15.59% | 28.48% |
| zero-rest fallback | 467 | 39.14% | 71.52% |
| total | 1,193 | 100% | 100% |

## Rejected-cohort comparison

The 540 approved choices are unchanged, so this table isolates the 653 rejected
episodes.

| Metric | sample-0 fallback | plurality/lowest-score fallback | Change |
|---|---:|---:|---:|
| rotation error | 92.02° | **85.68°** | -6.34° |
| floating | 7.29% | **3.33%** | -3.96 pp |
| rest speed | 0.00266 | **0.00225** | -15.2% |
| spike rate | **4.90%** | 8.73% | +3.83 pp |

Across the complete validation split, terminal support failure falls from
12.63% to 8.42%, while selected spike rate rises from 4.78% to 6.87%.

## Decision

The plurality fallback is materially better than arbitrary sample zero for
rotation, floating, rest speed and terminal support.  It should not yet replace
sample zero unchanged because its spike regression is material.  The next
selector revision should retain plurality grouping but add an explicit
within-cluster angular-spike gate or lexicographic spike-first selection.

## Artifacts

- `runs/kubric_shared_support_diffusion_v1/eval_seed1042_plurality_fallback.json`
- `exports/kubric_shared_support_diffusion_v1/plurality_candidates_seed20261014/`
