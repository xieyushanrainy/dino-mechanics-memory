# Realistic candidate ranker R1

## Goal

Learn an observation-conditioned likelihood over diffusion samples while
retaining the existing physics score as a validity/consensus constraint.

## Architecture and supervision

For each of 16 generated candidates, the ranker encodes:

- the observed DINO/trunk condition;
- a permutation-invariant mean/max summary of boundary-plane features;
- the six-channel trajectory token through a three-layer temporal CNN;
- seven deployable physics features (tail motion, clearance, angular motion,
  validity, rest event, and rest onset).

The head outputs one energy per candidate. A listwise target is formed from
future rotation and COM error on the 4,137-episode training split only.
Candidates without valid/rest support are masked from the target. Training rows
with no valid candidate are skipped because they contain no ranking signal.

At inference, the learned energy can rank only candidates that pass the same
non-penetration and rest-event gates. If fewer than four admissible candidates
exist, selection falls back to the physics score. Thus the head cannot trade a
lower learned energy for penetration or loss of rest consensus.

## Result

- candidate bank: 4,137 training episodes x 16 samples
- validation: 208 episodes x 16 samples, seed 1042
- selected ranker: epoch 10 of 80 by normalized rotation+COM objective
- sealed test split: unused

| subset | selector | rotation | COM RMSE | invalid | rest event |
|---|---|---:|---:|---:|---:|
| all | physics | 55.02 deg | 0.21457 | 0.0% | 99.04% |
| all | learned | 54.81 deg | 0.21219 | 0.0% | 99.04% |
| floor | physics | 40.89 deg | 0.20035 | 0.0% | 100% |
| floor | learned | 40.89 deg | 0.20316 | 0.0% | 100% |
| box | physics | 69.15 deg | 0.22879 | 0.0% | 98.08% |
| box | learned | 68.73 deg | 0.22121 | 0.0% | 98.08% |

The head gives a small improvement overall and a clearer box COM improvement,
without weakening the physics constraints. Floor COM regresses slightly. The
effect is small enough that independent sampling-seed evaluation is required
before promotion.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/R1_train_bank.pt`
- `runs/realistic_box_support_diffusion_v1/R1_ranker.pt`
- `runs/realistic_box_support_diffusion_v1/R1_ranker.json`

