# Failed and superseded experiment ledger

For the detailed deformation experiment chronology, metrics, dispositions, and
retained lessons, see `DEFORMATION_FAILED_EXPERIMENTS.md`.

This ledger explains why archived paths are not part of final architecture v2.
Archived code is in `../../archive/experimental_code/scripts/`.

## Rigid contact correction

| Experiment | Outcome | Final disposition |
|---|---|---|
| Gaussian linear then angular | Angular correction made floating more visible and did not reliably recover rotation. | Replaced by V3 linear-only. |
| Angular first, linear final | Rest/floating improved through the final linear stage, but angular accuracy remained weak. | Linear stage retained; angular stage removed. |
| Unified SE(3) v1/v2 | Joint objectives competed and did not improve selected contact metrics. | Not deployed. |
| Unified SE(3) V3 angular/joint | Joint versus linear changed rotation by only 0.015 degrees and slightly worsened point/angular-velocity error. | Freeze V3 linear only. |
| Extra rest/floating fine-tunes | Strong rest losses reduced convincing soft vertical rebound. | Apply rest correction only on the rigid route. |

## Material routing and soft correction

| Experiment | Outcome | Final disposition |
|---|---|---|
| Rigidity gate v1 | Included physical/trajectory-correlated inputs, making causality and shortcut use harder to audit. | Replaced by DINO-only v3. |
| DINO + static geometry gate v2 | Accurate, but geometry could exploit dataset radius/shape differences. | Replaced by DINO-only v3. |
| Learned soft rebound expert MVP | Plateaued at epoch 1; combined COM improved about 0.8% and point error about 0.5%, with negligible floor gain. | Frozen-global pass-through selected. |
| Joint soft rebound + angular expert | Increased some angular-path ratios but stayed far below target and slightly increased false floating. | Not deployed. |

## Deformation experiments

The single-object overfits, weighted rebalance, hard-UID, FiLM/counterfactual,
anti-collapse baseline, and Stage-2 refinement were diagnostic studies against
the original rigid-path/interaction contract. Their launchers remain archived.

Stage 1 of the direction curriculum is the sole retained working deformation
reference because it preserves visible amplitude while improving vector and
direction metrics. Its clean launcher is `../../scripts/train_deformation_stage1.csh`.
It still uses the old frozen angular rigid stack and an oracle rigidity label,
so it is not yet compatible with the new routed-pose deployment architecture.

## Retained evidence, not dependencies

Run directories are not deleted. They remain useful for plots and ablations,
but final v2 must not load angular, joint, learned-soft, geometry-gate, or old
interaction/deformation checkpoints. The authoritative component selection is
documented in `../MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V2.md`.
