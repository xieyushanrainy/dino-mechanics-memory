# Current generalisation stress-test artifacts

This file records the scripts and output locations used for the three test-time
stress tests reported in the PhysTrace thesis. Paths are relative to the
`dino-mechanics-memory` repository unless stated otherwise.

The current tests use the selected PhysTrace checkpoint without retraining and
operate on sealed-test objects. Older generic-material experiments and earlier
boundary-intervention output directories are not the reported versions.

## 1. Boundary intervention

The current boundary experiment is the contact-focused v3 protocol. It moves
the floor or one relevant box wall by `0.25r` and `0.50r` in both directions,
while keeping the two observed point clouds and DINO input fixed. An unrelated
box wall moved outward by `0.50r` is included as a control.

### Execution script

- `experiments/generalisation_stress_test_v1/run_test_boundary_intervention.py`
- Experiment identifier inside the script: `boundary_contact_intervention_v3`
- Canonical local command:

  ```bash
  conda run -n mpm-dino-poc python \
    experiments/generalisation_stress_test_v1/run_test_boundary_intervention.py \
    --device mps --mode overlay --resolution 512
  ```

The runner discovers a contact-relevant cohort before inference, writes each
condition's prediction and provenance, and produces its aggregate summary.
The completed result contains 38 cases: 12 rigid-floor, 12 rigid-box, 12
soft-floor and 2 soft-box cases. The thesis does not use the soft-box cases to
draw a wall-contact conclusion because they provide insufficient contact
evidence.

### Output locations

- Output root:
  `runs/evaluation_generalisation_stress_test_v1/boundary_contact_intervention_v3/`
- Selected cohort:
  `runs/evaluation_generalisation_stress_test_v1/boundary_contact_intervention_v3/contact_cohort.json`
- Aggregate statistics:
  `runs/evaluation_generalisation_stress_test_v1/boundary_contact_intervention_v3/result_summary.json`
- Run status:
  `runs/evaluation_generalisation_stress_test_v1/boundary_contact_intervention_v3/run_summary.json`
- Per-case data:
  `runs/evaluation_generalisation_stress_test_v1/boundary_contact_intervention_v3/<family>/<uid>/<environment>/rollout_<nn>/`

Each per-case directory contains `provenance.json` and one directory per
boundary condition. Condition directories contain the predicted trajectory
NPZ and, where requested, rendered frames and a keyframe strip.

### Thesis figure scripts and outputs

- Contact-timing plot script:
  `../thesis/phystrace-project-report/scripts/plot_boundary_interventions.py`
- Contact-timing figure:
  `../thesis/phystrace-project-report/figures/boundary_intervention_response.pdf`
- Additional qualitative boundary figures:
  `../thesis/phystrace-project-report/figures/boundary_intervention_rigid_floor.png`
  and
  `../thesis/phystrace-project-report/figures/boundary_intervention_rebound_velocity.png`

## 2. Appearance intervention

The reported appearance experiment is the bidirectional donor-material
transplant. A rigid object's rendered material is applied to a soft target and
vice versa. Target geometry, observed motion, boundaries, cameras, sampled
points and point--pixel correspondence remain fixed. DINO features are then
regenerated from the altered render before frozen PhysTrace inference.

### Execution and analysis scripts

- Main runner:
  `experiments/generalisation_stress_test_v1/run_test_donor_material_transplant.py`
- Blender worker:
  `experiments/generalisation_stress_test_v1/blender_appearance_pbr_and_projection.py`
- DINO regeneration helper:
  `experiments/generalisation_stress_test_v1/dino_regen.py`
- Statistical summary:
  `experiments/generalisation_stress_test_v1/summarize_donor_material_transplant.py`
- Thesis-grid renderer:
  `experiments/generalisation_stress_test_v1/render_appearance_transfer_grid.py`
- Canonical local run command:

  ```bash
  conda run -n mpm-dino-poc python \
    experiments/generalisation_stress_test_v1/run_test_donor_material_transplant.py \
    --device mps \
    --blender /Applications/Blender.app/Contents/MacOS/Blender
  ```

### Output locations

- Output root:
  `experiments/generalisation_stress_test_v1/outputs/donor_material_transplant/`
- Machine-readable statistics:
  `experiments/generalisation_stress_test_v1/outputs/donor_material_transplant/statistics.json`
- Written analysis:
  `experiments/generalisation_stress_test_v1/outputs/donor_material_transplant/ANALYSIS.md`
- Run status:
  `experiments/generalisation_stress_test_v1/outputs/donor_material_transplant/run_summary.json`
- Per-target data:
  `experiments/generalisation_stress_test_v1/outputs/donor_material_transplant/<family>/<uid>/`
- Generated experiment grid:
  `experiments/generalisation_stress_test_v1/outputs/donor_material_transplant/appearance_transfer_grid.png`
- Figure copied into the thesis:
  `../thesis/phystrace-project-report/figures/appearance_transfer_examples.png`

The experiment contains 20 bidirectional target interventions. Fifteen pass the
original-render reproduction check and form the reported quantitative cohort.

### Appearance-transfer success cases used in the thesis figure

The left column of the thesis figure shows two reproduction-passed targets for
which donor appearance changed the deployed material route:

| Direction | Target UID | Donor UID | Route | `p_soft` | Mean trajectory change |
|---|---|---|---|---:|---:|
| Soft appearance to rigid target | `3ab23db82b9b42e7af8fc1818c01b885` | `85979776d460417ea0db90a10a38122b` | rigid to soft | 0.101 to 0.976 | `0.612r` |
| Rigid appearance to soft target | `bb7f1005b8064564804ebec08df4fea9` | `6b00b5930b0f4516964d527ef0731386` | soft to rigid | 0.997 to 0.096 | `0.075r` |

The first row is the only reproduction-passed rigid target that changes to the
soft route. Five reproduction-passed soft targets change to the rigid route:

- `761f243d79484529945f80a5c14274bd`
- `940e2e9cd5004427954c74c0cfbb394d`
- `b1e50932b5bc496daa1f52837c844556`
- `bb7f1005b8064564804ebec08df4fea9`
- `c4723331d1a2400d942c00004d59e1cc`

## 3. Autoregressive rollout

The autoregressive test generates five frames per call and uses the last two
predicted frames as the observations for the next call. Eleven five-frame
chunks and one four-frame chunk cover frames 2--60. The reported comparison
uses standard one-shot inference, a teacher-forced control and the
fixed-reference autoregressive variant.

### Execution script

- `experiments/generalisation_stress_test_v1/run_test_autoregressive_rollout.py`
- Canonical local command:

  ```bash
  conda run -n mpm-dino-poc python \
    experiments/generalisation_stress_test_v1/run_test_autoregressive_rollout.py \
    --device mps
  ```

The completed run contains 24 cases: three rigid and three soft UIDs, two
boundary settings and two rollouts per UID.

### Output locations

- Output root:
  `runs/evaluation_generalisation_stress_test_v1/autoregressive_rollout/`
- Run status:
  `runs/evaluation_generalisation_stress_test_v1/autoregressive_rollout/run_summary.json`
- Per-case data:
  `runs/evaluation_generalisation_stress_test_v1/autoregressive_rollout/<family>/<uid>/<environment>/rollout_<nn>/`

Each per-case directory contains `provenance.json` with metrics for all rollout
methods and separate trajectory NPZ files for ground truth, one-shot,
teacher-forced, fixed-reference and re-anchored inference.

### Thesis figure script and output

- Plot script:
  `../thesis/phystrace-project-report/scripts/plot_autoregressive_error_curves.py`
- Figure:
  `../thesis/phystrace-project-report/figures/autoregressive_error_curves.pdf`

## Shared selection record

The original six-UID stress-test selection is stored at:

`runs/evaluation_generalisation_stress_test_v1/selection.json`

The autoregressive experiment uses this selection. The contact-focused boundary
runner performs a separate eligibility pass and may expand beyond these six
UIDs to obtain enough cases with relevant ground-truth contact. The donor-
material experiment uses ten rigid--soft pairs declared directly in
`run_test_donor_material_transplant.py`.
