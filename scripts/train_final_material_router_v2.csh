#!/bin/csh -f

# Train/resume the DINO-only gate and validate final architecture v2.
# The frozen global and V3 linear checkpoints are never modified. There is no
# learned soft expert: soft and abstaining routes use global pass-through.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_final_material_router_v2.csh [dataset_root]"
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
set GATE = "$RUN/material_gate/seed42"
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach FILE ($MANIFEST $COHORT $CONFIG $GLOBAL $RIGID)
  if (! -f "$FILE") then
    echo "ERROR: required frozen input missing: $FILE"
    exit 1
  endif
end
setenv PYTHONPATH src:scripts
mkdir -p "$GATE"
if (! -e "$GATE/metrics.json") then
  $PYTHON scripts/train_dino_material_gate_v3.py --dataset "$DATASET" --manifest "$MANIFEST" \
    --cohort-manifest "$COHORT" --config "$CONFIG" --output "$GATE" \
    --cache "$GATE/dino_features_all_rollouts.pt" --seed 42 --device cuda
  if ($status != 0) exit 1
endif

$PYTHON scripts/evaluate_material_routed_rigid_path_v2.py --dataset "$DATASET" \
  --manifest "$MANIFEST" --cohort-manifest "$COHORT" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --rigid-checkpoint "$RIGID" \
  --gate-checkpoint "$GATE/best.pt" --gate-metrics "$GATE/metrics.json" \
  --output "$RUN/final_v2_validation.json" --device cuda
