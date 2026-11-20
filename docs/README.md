# Documentation

## Start here

- [`FINAL_DIFFUSION_ARCHITECTURE_V1.md`](FINAL_DIFFUSION_ARCHITECTURE_V1.md):
  **selected E15d mixed rigid/soft diffusion architecture**, exact inputs,
  outputs, checkpoint graph, training, inference and validation evidence.
- [`MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md`](MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md):
  selected deterministic regression architecture.
- [`REALISTIC_RIGID_DIFFUSION_C1_WINNER_V1.md`](REALISTIC_RIGID_DIFFUSION_C1_WINNER_V1.md):
  selected rigid-only C1/B4 generator and physics consensus selector.
- [`RIGID_MULTIBOUNDARY_DATASET_V2.md`](RIGID_MULTIBOUNDARY_DATASET_V2.md):
  frozen floor/box dataset and split contract.
- [`EXPERIMENT_INDEX.md`](EXPERIMENT_INDEX.md): concise experiment-family
  index and archive map.

## Current model status

| Family | Selected model | Scope |
|---|---|---|
| Regression | Material-routed Memory-first v4 | One deterministic rigid/soft future |
| Rigid diffusion | B4 generator + C1 selector | Realistic floor/box rigid motion |
| Mixed diffusion | **E15d pressure/wrench generator** | Floor-only rigid/soft motion and deformation |

## Visual results

- [Regression gallery](https://phystrace.pages.dev/)
- [Rigid diffusion gallery](https://phystrace-c1-rigid.xieyushanrainy.chatgpt.site/)

The rigid gallery covers C1/B4 floor and box behaviour. The E15d document
records the later mixed rigid/soft extension and its present floor-only scope.

## Generalisation stress test

- `BOUNDARY_RESPONSE_VS_PROJECTION_V1.md`: boundary-intervention response and
  contact-threshold analysis on `boundary_contact_intervention_v3`.
- `../experiments/generalisation_stress_test_v1/CURRENT_STRESS_TEST_ARTIFACTS.md`:
  scripts and output locations for the reported test-time experiments.

## Archives

- [`archive/dino_soft_diffusion_v1/`](archive/dino_soft_diffusion_v1/): E0--E14
  development notes, E16 consolidation attempt, and the original chronological
  ledger.
- [`archive/README.md`](archive/README.md): earlier deformation, routing and
  rigid-path records.
- [`../archive/experimental_code/`](../archive/experimental_code/): inactive
  launchers, evaluators and model variants.

Archived material remains useful evidence, but it is not an active model
recommendation.
