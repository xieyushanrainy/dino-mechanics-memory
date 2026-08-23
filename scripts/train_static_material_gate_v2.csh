#!/bin/csh -f

# DINO-only gate, then fresh joint soft SE(3) expert on the frozen global base.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_static_material_gate_v2.csh [dataset_root]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv == 1) set DATASET = "$1"
set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set COHORT = data/manifests/deformation_pure_cohorts_v1_candidate.json
set CONFIG = config/rigid_multiboundary_v2.json
set GLOBAL = runs/official_rigid_multiboundary_v2/global/seed42/best.pt
set RIGID = runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt
set RUN = runs/material_routed_contact_dino_gate_v3
set SOFT = "$RUN/soft_joint_fresh/seed42"
set OUTPUT = "$RUN/material_gate/seed42"
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach FILE ($MANIFEST $COHORT $CONFIG $GLOBAL $RIGID)
  if (! -f "$FILE") then
    echo "ERROR: required frozen input missing: $FILE"
    exit 1
  endif
end
setenv PYTHONPATH src:scripts
mkdir -p "$SOFT" "$OUTPUT"
# The material gate is upstream and independent: it sees no trunk or expert
# output and can be completed before either downstream routing destination.
if (! -e "$OUTPUT/metrics.json") then
  $PYTHON scripts/train_causal_material_gate_mvp.py --dataset "$DATASET" --manifest "$MANIFEST" \
    --cohort-manifest "$COHORT" --config "$CONFIG" --output "$OUTPUT" \
    --cache "$OUTPUT/dino_features_all_rollouts.pt" --seed 42 --device cuda
  if ($status != 0) exit 1
endif

if (! -e "$SOFT/complete.json") then
  if (-e "$SOFT/best.pt" && ! -e "$SOFT/latest.pt") then
    echo "ERROR: joint soft expert has best.pt but no resumable latest.pt"
    exit 1
  endif
  $PYTHON scripts/train_soft_joint_se3_expert_v2.py --dataset "$DATASET" --manifest "$MANIFEST" \
    --config "$CONFIG" --global-checkpoint "$GLOBAL" --rigid-checkpoint "$RIGID" \
    --output "$SOFT" --seed 42 --device cuda
  if ($status != 0) exit 1
endif

$PYTHON scripts/evaluate_material_routed_contact_mvp.py --dataset "$DATASET" --manifest "$MANIFEST" \
  --cohort-manifest "$COHORT" --config "$CONFIG" --global-checkpoint "$GLOBAL" \
  --rigid-checkpoint "$RIGID" --soft-checkpoint "$SOFT/best.pt" \
  --gate-checkpoint "$OUTPUT/best.pt" --gate-metrics "$OUTPUT/metrics.json" \
  --output "$RUN/validation.json" --device cuda
