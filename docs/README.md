# Documentation map

## Authoritative

- `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md`: standalone authoritative
  architecture, including physical-trunk training, routing, every deployed
  layer, causal multi-bounce loss, training/inference and selected evidence.
- `RIGID_MULTIBOUNDARY_DATASET_V2.md`: frozen floor/box dataset contract.

## Selected deformation reference

- `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md`: selected causal-only
  multi-bounce design and checkpoint contract.
- `../scripts/train_material_routed_deformation_multibounce_v4.csh`: selected
  causal-v4-only training launcher.

## Active contact experiment

- `SOFT_POST_DEFORMATION_CONTACT_MVP.md`: isolated post-V4 support-gap and
  non-penetration experiment.
- `../scripts/train_soft_post_deformation_contact_mvp.csh`: lab launcher; the
  selected V4 stack is frozen and remains unchanged.

## Generalisation stress test

- `BOUNDARY_RESPONSE_VS_PROJECTION_V1.md`: whether the boundary-intervention
  trajectory change is a genuine model response or an artefact of the
  non-penetration projection, and why the contact threshold stays at `0.01r`.
  Measured on the 38 cases of `boundary_contact_intervention_v3`.
- `../experiments/generalisation_stress_test_v1/CURRENT_STRESS_TEST_ARTIFACTS.md`:
  scripts and output locations for the three reported test-time experiments.

## Open rotation investigation

- `ROTATION_FAILURE_DIAGNOSIS_V1.md`: audit of why rotation is under-predicted
  and why objects settle at implausible angles. Covers the frozen global trunk,
  its objective, and the contact path. Includes dataset measurements that
  invalidate several rotation conclusions carried over from earlier work, and a
  ranked list of hypotheses ruled out by measurement. No training run was
  executed for it.

`STAGE1_DEFORMATION_WORKING_CHECKPOINT.md` is retained as earlier anti-collapse
research evidence rather than the current selected design.

## Historical deformation development

Superseded methodology is under `archive/`; obsolete material-routed launchers
are under `../archive/experimental_code/scripts/`. They are not active entry
points.

The supported runtime path is: frozen global trunk -> DINO-only v3 gate -> V3
linear rigid correction for confident rigid objects, or frozen-global
pass-through for soft/uncertain objects. No angular or learned soft corrector is
part of architecture v4. Soft/uncertain deformation uses the deterministic
amplitude-aware multi-bounce COM clock described in the authoritative document.

Historical designs and failed experiments are under `archive/`. Code needed
only to reproduce those experiments is under `../archive/experimental_code/`.
The detailed deformation failure ledger is
`archive/DEFORMATION_FAILED_EXPERIMENTS.md`.

The interaction-ablation result, including why only the learned interaction
trunk remains in V4, is recorded in
`archive/INTERACTION_ABLATION_V4.md`.
