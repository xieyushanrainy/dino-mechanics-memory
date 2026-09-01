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

## Rotation investigation (concluded)

- `ROTATION_CONCLUSIONS_V1.md`: **start here.** The argument and the evidence for
  why rotation is not solvable in either the physical trunk or the rigid
  correction head, with the full experiment ledger.
- `ROTATION_BOTTLENECK_PROBE_RESULTS_V1.md`: the measurement record behind it —
  nine probes and three trained runs, chronological, with every caveat.
- `ROTATION_ESSENTIAL_PROBLEMS_AND_TEST_PLAN.md`: the hypothesis test plan the
  investigation followed. Several of its priority-zero hypotheses were
  subsequently falsified; see the conclusions document.
- `ROTATION_NEXT_DIRECTIONS_V1.md`: the five candidate directions considered
  after the ceiling result, ranked, with two gating probes implemented but
  **not yet run**.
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
