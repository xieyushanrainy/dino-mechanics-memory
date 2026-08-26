#!/bin/csh -f

# Overnight two-arm ablation based on the verified v3.1 foundation.
# Arm A: causal routed-COM multi-bounce damping only.
# Arm B: the same loss plus 0.1 event-relative incremental GT guidance.
# Both start fresh; neither loads v3.1/v3.2 deformation weights.
if ($#argv > 2) then
  echo "Usage: csh -f scripts/train_material_routed_deformation_multibounce_v4_ablation.csh [dataset_root] [output_root]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv >= 1) set DATASET = "$1"
set OUTPUT_ROOT = "runs"
if ($#argv == 2) set OUTPUT_ROOT = "$2"
set CAUSAL_OUTPUT = "$OUTPUT_ROOT/material_routed_deformation_directional_mvp_v4_multibounce/seed42"
set GUIDED_OUTPUT = "$OUTPUT_ROOT/material_routed_deformation_directional_mvp_v4_multibounce_gt_incremental/seed42"
set MANIFEST = "data/manifests/deformation_pure_cohorts_v1_candidate.json"
set CONFIG = "config/deformation_stage1_v1.json"
set GLOBAL = "runs/official_rigid_multiboundary_v2/global/seed42/best.pt"
set RIGID = "runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt"
set GATE = "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt"
set GATE_METRICS = "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/metrics.json"
set BANK = "runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt"
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach INPUT ($MANIFEST $CONFIG $GLOBAL $RIGID $GATE $GATE_METRICS $BANK)
  if (! -f "$INPUT") then
    echo "ERROR: required input missing: $INPUT"
    exit 1
  endif
end
setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"

echo "Starting arm A: routed-COM causal multi-bounce"
$PYTHON -m dino_mechanics_memory.cli train material-routed-deformation-directional-mvp-v4-multibounce \
  --dataset "$DATASET" --manifest "$MANIFEST" --output "$CAUSAL_OUTPUT" \
  --seed 42 --config "$CONFIG" --device cuda \
  --epochs 120 --draws 320 --lr 0.0003 --patience 20 --accumulation 4 \
  --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 \
  --global-checkpoint "$GLOBAL" --rigid-checkpoint "$RIGID" \
  --gate-checkpoint "$GATE" --gate-metrics "$GATE_METRICS" --bank "$BANK"
if ($status != 0) then
  echo "ERROR: causal multi-bounce arm failed; guided arm was not started"
  exit 1
endif

echo "Starting arm B: causal multi-bounce plus incremental GT guidance"
$PYTHON -m dino_mechanics_memory.cli train material-routed-deformation-directional-mvp-v4-multibounce-gt-incremental \
  --dataset "$DATASET" --manifest "$MANIFEST" --output "$GUIDED_OUTPUT" \
  --seed 42 --config "$CONFIG" --device cuda \
  --epochs 120 --draws 320 --lr 0.0003 --patience 20 --accumulation 4 \
  --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 \
  --global-checkpoint "$GLOBAL" --rigid-checkpoint "$RIGID" \
  --gate-checkpoint "$GATE" --gate-metrics "$GATE_METRICS" --bank "$BANK"
if ($status != 0) exit 1

echo "Both multi-bounce v4 ablation arms completed"
