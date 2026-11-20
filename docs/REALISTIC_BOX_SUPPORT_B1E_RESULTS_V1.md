# Realistic box support B1e: formal plateau

## Method

Resume B1d at `2e-6` with validation checks every 500 updates, minimum 2,000
updates, patience four, and minimum material improvement `5e-4`. Training stops
when four consecutive checks fail that threshold.

## Convergence

The run stopped after 2,500 updates (11.3 minutes) with four stale checks. The
selected checkpoint is step 500 of the continuation. Later raw objective
changes were below the predeclared material-improvement threshold. This is the
first protected box run to meet the formal plateau rule.

## Deployable rollout comparison

| box metric | B1d | B1e plateau |
|---|---:|---:|
| best-of-16 rotation | 37.92 deg | 37.09 deg |
| selected rotation | 69.35 deg | 68.45 deg |
| selected COM RMSE | 0.22843 | 0.22942 |
| invalid / floating | 0% / 0% | 0% / 0% |
| rest speed | 0.01272 | 0.01386 |
| spike | 12.50% | 8.65% |

Floor results remain bit-for-bit unchanged by the protected architecture. B1e
is promoted as the final generator because rotation and spike improve
materially while the COM/rest regressions are small. The separately trained
B1d ranker transfers to B1e as a conservative COM refinement, but does not
improve B1e box rotation; a generator-matched ranker is the next experiment.

No oracle future information, output projection, or sealed-test example is
used.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/B1e_final_plateau.json`
- `runs/realistic_box_support_diffusion_v1/B1e_final_plateau_best.pt`
- `runs/realistic_box_support_diffusion_v1/B1e_final_plateau_eval.json`
- `runs/realistic_box_support_diffusion_v1/B1e_R3_integrated_eval.json`

