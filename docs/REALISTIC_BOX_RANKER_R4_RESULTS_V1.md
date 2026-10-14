# Realistic candidate ranker R4: plateau-generator matching

## Question

Does regenerating the complete candidate bank and retraining on the final B1e
generator remove the ranker's rotation/COM tradeoff?

## Method

- regenerate 4,137 training episodes x 16 candidates from B1e;
- regenerate three 208-episode validation banks (seeds 1042, 17, 2718);
- train the same listwise ranker for 80 epochs;
- retain epoch 35 by the predefined normalized rotation+COM objective;
- test pure learned, physics blend, and the 0.05 physics trust region.

## Result

Across three validation seeds, pure learned selection changes:

- rotation: 56.04 deg to 57.00 deg (worse by 0.96 deg);
- COM: 0.21345 to 0.21016 (better by 0.00328);
- box rotation: 71.12 deg to 71.73 deg (worse by 0.61 deg);
- box COM: 0.22828 to 0.22608 (better by 0.00221).

The seed-1042 integrated 0.05 trust-region selector improves COM from 0.21489
to 0.21162, but rotation worsens from 54.67 to 54.75 and spike rises from
13.94% to 14.42%. It is therefore not a Pareto improvement and is not promoted.

## Interpretation

Generator mismatch was not the cause. The current observation/candidate
features contain useful translational ranking signal but insufficient evidence
for the correct rotational future. Equal rotation/COM listwise supervision
allows the stronger COM signal to dominate checkpoint selection. The next
bounded iteration increases rotation weight in the ranking target; if that
also fails, B1e with physics-only consensus remains the final deployable stack.

The sealed test split remains unused.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/R4_train_bank.pt`
- `runs/realistic_box_support_diffusion_v1/R4_ranker.pt`
- `runs/realistic_box_support_diffusion_v1/R4_ranker_robustness.json`
- `runs/realistic_box_support_diffusion_v1/R4_integrated_trust_eval.json`

