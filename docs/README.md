# Documentation map

## Start here

- `EXPERIMENT_INDEX.md`: comprehensive grouped index of experiment plans,
  results, audits, selected models, and archived work.
- `FINAL_CONSOLIDATED_DIFFUSION_ARCHITECTURE_V1.md`: **current selected mixed
  rigid/soft diffusion model.** One post-trunk checkpoint, one-command training
  schedule, inputs/outputs, architecture, validation, and inference command.
- `FINAL_DIFFUSION_ARCHITECTURE_V1.md`: final documented E15d architecture,
  retained as the superseded checkpoint-chain research record.
- `DINO_SOFT_DIFFUSION_V1_SUMMARY.md`: mixed rigid/soft diffusion programme.
- `REALISTIC_RIGID_DIFFUSION_C1_WINNER_V1.md`: selected deployable rigid-only
  C1 model.

The remainder of this page preserves the older project map. Use
`EXPERIMENT_INDEX.md` when looking for a particular experiment.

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

## Rotation, plan v2/v3 (current)

- `REALISTIC_RIGID_DIFFUSION_C1_WINNER_V1.md`: **winning rigid-only model.**
  Documents the B4 boundary-aware two-pass generator, C1 soft-support consensus,
  plain-language data flow, geometry-aware coordinate conversion, exact
  deployable inputs/outputs, evidence for selecting C1 over C2, and current
  limitations.
- `MECHANICS_DIFFUSION_RESULTS_V1.md`: learned-only contact/impulse diffusion
  probe with step-updated plane attention and the boundary GNN. Both oracle-
  contact architectures fail raw-path validity; the result isolates a missing
  structural impulse-to-state transition rather than missing boundary features.
- `IMPULSE_RECURRENCE_DIFFUSION_RESULTS_V1.md`: causal learned-only wrench
  diffusion with differentiable COM/rotation integration. Oracle reconstruction
  passes, but oracle-contact generation fails raw rotation, boundary, rest and
  joint-plausibility gates; predicted contact is therefore not run.
- `IMPULSE_RECURRENCE_DIFFUSION_PLAN_V1.md`: preregistered recurrence,
  evaluation gates and adaptive path-loss/lever-arm ablations for that probe.
- `NET_WRENCH_BOUNDARY_DIFFUSION_RESULTS_V1.md`: active eight-hour iterative
  probe. Compact net-wrench reconstruction passes, while the first oracle-contact
  epsilon branch converges to penetration-heavy raw rollouts and is rejected.
- `NET_WRENCH_BOUNDARY_DIFFUSION_PLAN_V1.md`: compact causal wrench design,
  boundary-aware losses, raw-rollout gates and registered epsilon/x0 sequence.
- `NET_WRENCH_BOUNDARY_DIFFUSION_RESULTS_V1.md`: now includes the corrected
  single-object Kubric clearance-coordinate result: 0% penetration, under 5%
  floating and about 91% joint-plausible coverage without projection. K1's
  legacy padded-COM control is explicitly retracted.
- `MECHANICS_DIFFUSION_PLAN_V1.md`: preregistered sequence, controls and gates for
  that probe.
- `DIFFUSION_RIGID_TRACE_RESULTS_V1.md`: five-hour conditional diffusion probe
  on full single-object Kubric and complete non-test realistic rigid v3. Joint
  incremental SE(3) is feasible and improves best-of-8 coverage, with a
  matched-spread Kubric null; committed prediction remains worse on realistic
  data, so this is a research direction rather than a selected runtime path.
- `PLAN_V2_MEAN_COLLAPSE.md`: the plan these sessions work against — the
  mean-collapse diagnosis and its measurements. Note the 2026-10-05 retraction
  banner at the top.
- `PLAN_V3_MAGNITUDE_TERM_RESULTS_V1.md`: **start here for the current state.**
  Turn magnitude holds 11.62° of real headroom and is closed on four routes; the
  blocker is not predicting magnitude but knowing *which* episodes the trunk got
  wrong. Net error change zero. Ends by relocating the problem to the 31.5°
  axis/heading residual.
- `STEP3_THREE_VERSIONS_RUNBOOK.md`: three versions of step 3 for three hosts —
  what each tests, the commands, and the reading pre-registered before any ran.
- `STEP01_DISTRIBUTIONAL_RESULTS_V1.md`: steps 0–2 of that plan, run. A motion
  metric that the shipped pipeline fails, a mixture that hedges uniformly, and NLL
  training passing its gate. Also records that E22's NLL figures cannot be
  attributed to any checkpoint on disk.
- `EXECUTION_PLAN_DISTRIBUTIONAL_V1.md`: **the current plan.** Four steps with
  their gates, the measured list of things not to retry, and the one untested
  lever that could reduce the irreducible error rather than work around it.
- `E49_SURVIVAL_SKEW_V1.md`: why no gradient statistic in this project currently
  supports an argument about which loss terms can train — both measures tried
  were artefacts.
- `PLAN_V2_RESULTS_STABLE_FACE_READOUT.md`: the hull-support-face readout, the
  best inference-time resting-pose result here, **shelved** — read §9 first.
- `STAGE2_SETTLED_LOSS_RESULTS_V1.md`: the settled-loss null. The null stands;
  every explanation offered for it has been withdrawn.

## Rotation investigation (concluded)

- `ROTATION_CONCLUSIONS_V1.md`: **start here for that investigation.** The
  argument and the evidence for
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
