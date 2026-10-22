# Experiment documentation index

This is the navigation page for experiment plans, results, audits, and selected
architectures in this repository. Start with the selected-result documents in
the first section, then follow the family-specific chronology.

## Current selected results and architecture records

- `FINAL_CONSOLIDATED_DIFFUSION_ARCHITECTURE_V1.md` — **selected E16g mixed
  rigid/soft model:** one self-contained post-trunk checkpoint, direct joint
  state, exact one-command training schedule, and matched validation audit.
- `FINAL_DIFFUSION_ARCHITECTURE_V1.md` — final E15d point-pressure/wrench
  checkpoint-chain architecture, retained as superseded research evidence.
- `DINO_SOFT_DIFFUSION_V1_SUMMARY.md` — mixed rigid/soft diffusion summary.
- `REALISTIC_RIGID_DIFFUSION_C1_WINNER_V1.md` — selected realistic rigid-only
  C1 generator and consensus selector.
- `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md` — authoritative earlier
  non-generative material-routed architecture.
- `RIGID_MULTIBOUNDARY_DATASET_V2.md` — frozen floor/box dataset contract.
- `HANDOVER_2026_10_09.md` — project handover and historical operating context.

## Mixed rigid/soft DINO diffusion: E0--E16

The chronological sequence and selected checkpoints are summarized in
`../experiments/dino_soft_diffusion_v1/README.md`.

- `DINO_SOFT_DIFFUSION_E0_AUDIT.md` — DINO/material/dynamics feasibility.
- `DINO_SOFT_DIFFUSION_E1_PATH.md` and
  `DINO_SOFT_DIFFUSION_E1B_DISTILLED_PATH.md` — protected mixed-material path.
- `DINO_SOFT_DIFFUSION_E2_JOINT_DEFORMATION.md` — joint point deformation.
- `DINO_SOFT_DIFFUSION_E3_HIGH_NOISE.md` — high-noise training.
- `DINO_SOFT_DIFFUSION_E4_CLEAN_PATH.md` — clean-path conditioning.
- `DINO_SOFT_DIFFUSION_E5_POSE_GEOMETRY.md` — pose/contact geometry.
- `DINO_SOFT_DIFFUSION_E6_WORLD_FRAME.md` — world-frame deformation.
- `DINO_SOFT_DIFFUSION_E7A_LATENT_AUTOENCODER.md`,
  `DINO_SOFT_DIFFUSION_E7B_LATENT_DIFFUSION.md`,
  `DINO_SOFT_DIFFUSION_E7C_VELOCITY.md`, and
  `DINO_SOFT_DIFFUSION_E7D_PER_FRAME_NORMALIZATION.md` — compact latent series.
- `DINO_SOFT_DIFFUSION_E8A_CONTACT_AUTOENCODER.md`,
  `DINO_SOFT_DIFFUSION_E8B_CONTACT_PREDICTOR.md`,
  `DINO_SOFT_DIFFUSION_E8C_CONTACT_LATENT_DIFFUSION.md`,
  `DINO_SOFT_DIFFUSION_E8D_ORACLE_CONTACT.md`, and
  `DINO_SOFT_DIFFUSION_E8E_CONTACT_PHYSICS.md` — contact-centred series.
- `DINO_SOFT_DIFFUSION_E9A_EXPLICIT_REPRESENTATION.md`,
  `DINO_SOFT_DIFFUSION_E9A2_RIGID_SUPPRESSION.md`,
  `DINO_SOFT_DIFFUSION_E9A3_STRONG_RIGID.md`, and
  `DINO_SOFT_DIFFUSION_E9B_EXPLICIT_STATE_DIFFUSION.md` — explicit deformation
  coefficients and residual propagation.
- `DINO_SOFT_DIFFUSION_E10A_GRAPH_AUTOENCODER.md`,
  `DINO_SOFT_DIFFUSION_E10A2_GRAPH_REFINER.md`, and
  `DINO_SOFT_DIFFUSION_E10B_E10E_GRAPH_GENERATION.md` — multiscale graph series.
- `DINO_SOFT_DIFFUSION_E11A_COUPLED_RANKING.md`,
  `DINO_SOFT_DIFFUSION_E11B_COUPLED_GENERATION.md`,
  `DINO_SOFT_DIFFUSION_E11C_AMPLITUDE_FINETUNE.md`, and
  `DINO_SOFT_DIFFUSION_E11D_JOINT_RANKING.md` — coupled generation/ranking.
- `DINO_SOFT_DIFFUSION_E12A_PHYSICS_SELECTOR.md` and
  `DINO_SOFT_DIFFUSION_E12B_STATE_AWARE_RANKING.md` — physics-aware selection.
- `DINO_SOFT_DIFFUSION_E13A_DISSIPATIVE_GENERATION.md`,
  `DINO_SOFT_DIFFUSION_E13B_PHYSICS_HEADS.md`,
  `DINO_SOFT_DIFFUSION_E13C_DISSIPATIVE_SELECTOR.md`, and
  `DINO_SOFT_DIFFUSION_E13_CONTACT_GEOMETRY_AUDIT.md` — dissipation, resting,
  and contact-geometry series.
- `DINO_SOFT_DIFFUSION_E16_CONSOLIDATION_PLAN.md`,
  `DINO_SOFT_DIFFUSION_E16A_RESOURCE_GATE.md`,
  `DINO_SOFT_DIFFUSION_E16B_REPRESENTATION_GATE.md`,
  `DINO_SOFT_DIFFUSION_E16C_DIRECT_BASELINE.md`,
  `DINO_SOFT_DIFFUSION_E16D_BALANCED_ROLLIN.md`,
  `DINO_SOFT_DIFFUSION_E16E_PATH_ROLLIN.md`, and
  `DINO_SOFT_DIFFUSION_E16F_GENTLE_PATH_ROLLIN.md` — dependency cleanup,
  from-scratch representation, failed direct baseline, roll-in corrections,
  and the schedule validated by selected E16g.
- `DINO_SOFT_DIFFUSION_E14_PATCH_WRENCH.md` — distributed contact patch and
  wrench generation.
- `DINO_SOFT_DIFFUSION_E15_DYNAMIC_PRESSURE.md` — inverse-wrench audit,
  point-pressure decoder, reverse unrolling, generated-state roll-in, and final
  ablation.

## Rigid diffusion and learned contact mechanics

- `DIFFUSION_RIGID_TRACE_RESULTS_V1.md` — initial SE(3) diffusion probe.
- `CONTACT_CONDITIONED_DIFFUSION_PLAN_V1.md` and
  `CONTACT_CONDITIONED_DIFFUSION_RESULTS_V1.md` — contact plan and boundary
  conditioning.
- `DIFFUSION_PHYSICS_CORRECTION_PLAN_V1.md` and
  `DIFFUSION_PHYSICS_CORRECTION_RESULTS_V1.md` — learned physics correction.
- `MECHANICS_DIFFUSION_PLAN_V1.md` and `MECHANICS_DIFFUSION_RESULTS_V1.md` —
  impulse/contact diffusion.
- `IMPULSE_RECURRENCE_DIFFUSION_PLAN_V1.md` and
  `IMPULSE_RECURRENCE_DIFFUSION_RESULTS_V1.md` — differentiable mechanics
  recurrence.
- `NET_WRENCH_BOUNDARY_DIFFUSION_PLAN_V1.md` and
  `NET_WRENCH_BOUNDARY_DIFFUSION_RESULTS_V1.md` — net-wrench boundary model.
- `KUBRIC_SHARED_SUPPORT_DIFFUSION_PLAN_V1.md` and
  `KUBRIC_SHARED_SUPPORT_DIFFUSION_RESULTS_V1.md` — shared support diffusion.
- `KUBRIC_SUPPORT_DIFFUSION_PLAN_V1.md` and
  `KUBRIC_SUPPORT_DIFFUSION_RESULTS_V1.md` — earlier support diffusion.
- `KUBRIC_PLURALITY_FALLBACK_RESULTS_V1.md` — consensus plurality fallback.

## Generic boundaries and object interaction

- `KUBRIC_GENERIC_BOUNDARY_PLAN_V1.md` — registered extension plan.
- `KUBRIC_GENERIC_BOUNDARY_AUDIT_V1.md` — dataset/boundary audit.
- `KUBRIC_GENERIC_BOUNDARY_G0_RESULTS_V1.md`,
  `KUBRIC_GENERIC_BOUNDARY_G1_RESULTS_V1.md`,
  `KUBRIC_GENERIC_BOUNDARY_G2_RESULTS_V1.md`,
  `KUBRIC_GENERIC_BOUNDARY_G3_RESULTS_V1.md`,
  `KUBRIC_GENERIC_BOUNDARY_G4_RESULTS_V1.md`,
  `KUBRIC_GENERIC_BOUNDARY_G5_RESULTS_V1.md`,
  `KUBRIC_GENERIC_BOUNDARY_G6_RESULTS_V1.md`, and
  `KUBRIC_GENERIC_BOUNDARY_G7_RESULTS_V1.md` — sequential generic-boundary
  experiments.
- `KUBRIC_GENERIC_BOUNDARY_FINAL_V1.md` — final generic-boundary conclusion.
- `KUBRIC_DATASET_GAP_ANALYSIS_V1.md` and `KUBRIC_DESIGN_PROBES_V1.md` —
  dataset limitations and early probes.
- `MULTI_OBJECT_ARCHITECTURE_DESIGN_V1.md` — multiple point-cloud object design.
- `OBJECT_COLLISION_EXTENSION_EFFORT_V1.md` — multi-object collision attempt and
  archival decision.
- `../experiments/kubric_generic_boundary_v1/README.md` — executable sequence.
- `../experiments/rigid_interaction_contact_pilot_v1/README.md` — interaction
  pilot.

## Realistic floor, box, support, ranking, and selection

- `REALISTIC_FLOOR_SUPPORT_DIFFUSION_RESULTS_V1.md` — floor diffusion transfer.
- `REALISTIC_FLOOR_SUPPORT_R1_RESULTS_V1.md` and
  `REALISTIC_FLOOR_SUPPORT_R2_RESULTS_V1.md` — realistic floor follow-ups.
- `REALISTIC_BOX_SUPPORT_DIFFUSION_PLAN_V1.md` — box-support plan.
- `REALISTIC_BOX_SUPPORT_B0_RESULTS_V1.md`,
  `REALISTIC_BOX_SUPPORT_B1_RESULTS_V1.md`,
  `REALISTIC_BOX_SUPPORT_B1B_RESULTS_V1.md`,
  `REALISTIC_BOX_SUPPORT_B1C_RESULTS_V1.md`,
  `REALISTIC_BOX_SUPPORT_B1D_RESULTS_V1.md`,
  `REALISTIC_BOX_SUPPORT_B1E_RESULTS_V1.md`,
  `REALISTIC_BOX_SUPPORT_B2_RESULTS_V1.md`, and
  `REALISTIC_BOX_SUPPORT_B3_RESULTS_V1.md` — boundary/support sequence.
- `REALISTIC_BOX_REST_MOTION_B4_RESULTS_V1.md` — rest-motion generator.
- `REALISTIC_BOX_SUPPORT_MARGIN_B5_RESULTS_V1.md` — support-margin experiment.
- `REALISTIC_BOX_RANKER_R1_RESULTS_V1.md`,
  `REALISTIC_BOX_RANKER_R1B_RESULTS_V1.md`,
  `REALISTIC_BOX_RANKER_R2_RESULTS_V1.md`,
  `REALISTIC_BOX_RANKER_R3_RESULTS_V1.md`,
  `REALISTIC_BOX_RANKER_R4_RESULTS_V1.md`, and
  `REALISTIC_BOX_RANKER_R5_RESULTS_V1.md` — learned ranking sequence.
- `REALISTIC_SUPPORT_CONSENSUS_C1_AUDIT_V1.md` — selected C1 consensus audit.
- `REALISTIC_SUPPORT_FALLBACK_C2_RESULTS_V1.md` — C2 fallback comparison.
- `SUPPORT_AWARE_CONSENSUS_AND_DIFFUSION_FIX_V1.md` — support-area scoring and
  model-side follow-up.
- `REALISTIC_BOX_TEST_RENDER_AUDIT_V1.md` — render/test-set provenance audit.

## Rotation, mean collapse, and distributional investigations

- `PLAN_V2_MEAN_COLLAPSE.md`, `EXPERIMENT_PLAN_V2.md`, and
  `PLAN_V2_RESULTS_STABLE_FACE_READOUT.md` — mean-collapse diagnosis and stable
  face readout.
- `EXECUTION_PLAN_RIGID_V3.md`, `PLAN_V3_MAGNITUDE_TERM_RESULTS_V1.md`, and
  `STEP3_THREE_VERSIONS_RUNBOOK.md` — rigid v3 sequence.
- `ROTATION_FAILURE_CATALOGUE_V1.md`, `ROTATION_FAILURE_DIAGNOSIS_V1.md`,
  `ROTATION_ESSENTIAL_PROBLEMS_AND_TEST_PLAN.md`,
  `ROTATION_BOTTLENECK_PROBE_RESULTS_V1.md`,
  `ROTATION_MULTIMODALITY_RESULTS_V1.md`, `ROTATION_CONCLUSIONS_V1.md`, and
  `ROTATION_NEXT_DIRECTIONS_V1.md` — complete rotation investigation.
- `ROTATION_STATE_AND_TO_TRY_V1.md` — earlier rotation status and candidate
  experiments retained for chronology.
- `DISTRIBUTIONAL_ARCHITECTURE_SURVEY_V1.md`,
  `EXECUTION_PLAN_DISTRIBUTIONAL_V1.md`, `STEP01_DISTRIBUTIONAL_RESULTS_V1.md`,
  `E15_MIXTURE_HEAD_RESULTS_V1.md`, `E22_MIXTURE_DENSITY_RESULTS_V1.md`,
  `E23_SYMMETRY_AUDIT_RESULTS_V1.md`, `E33_HEADING_READOUT_V1.md`,
  `E49_SURVIVAL_SKEW_V1.md`, `K6_KUBRIC_MIXTURE_V1.md`,
  `T8_HEADING_OBJECTIVE_V1.md`, and `R1_ABSOLUTE_POSE_HEAD_ANALYSIS_V1.md` —
  distributional and heading probes.

## Earlier staged deformation and material routing

- `ARCHITECTURE_REVAMP_V1.md`, `MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md`,
  and `SOFT_POST_DEFORMATION_CONTACT_MVP.md` — selected earlier architecture and
  contact extension.
- `STAGE1_DATA_RESULTS_V1.md`, `STAGE1_DEFORMATION_WORKING_CHECKPOINT.md`,
  `STAGE2_SETTLED_LOSS_RESULTS_V1.md`, `STAGE3_PROBE_RESULTS_V1.md`,
  `STAGE5_GENERATIVE_HEAD_DESIGN_V1.md`, and `STAGE5_RESULTS_V1.md` — staged
  deformation development.
- `EXECUTION_PLAN_STAGE3_V1.md`, `OVERNIGHT_STAGES_ABCD_RESULTS_V1.md`, and
  `ROUND2_RESULTS_V1.md` — execution plans and iteration summaries.
- `../experiments/angular_contact_expert_v1/README.md` and
  `../experiments/rotation_rigid_prior_twopass_v1/README.md` — specialist model
  experiment sequences.

## Archived and superseded work

The archive index is `archive/README.md`. It links failed deformation studies,
older material-routing designs, interaction ablations, dataset compatibility,
the earlier rigid-path handover, and deprecated architecture records. Archived
files are evidence and reproduction context, not active model recommendations.
