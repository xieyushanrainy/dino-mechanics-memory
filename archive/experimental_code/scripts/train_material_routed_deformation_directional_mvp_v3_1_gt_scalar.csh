#!/bin/csh -f

# Recommended v3.1 contrast: start fresh from the authoritative routed soft
# path, retain the v2 directional base, and add only causal-phase-aligned,
# pose-invariant scalar GT guidance plus weak relative top stability.
if ($#argv > 2) then
  echo "Usage: csh -f scripts/train_material_routed_deformation_directional_mvp_v3_1_gt_scalar.csh [dataset_root] [output]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv >= 1) set DATASET = "$1"
set OUTPUT = "runs/material_routed_deformation_directional_mvp_v3_1_gt_scalar/seed42"
if ($#argv == 2) set OUTPUT = "$2"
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
$PYTHON -m dino_mechanics_memory.cli train material-routed-deformation-directional-mvp-v3-1-gt-scalar \
  --dataset "$DATASET" --manifest "$MANIFEST" --output "$OUTPUT" \
  --seed 42 --config "$CONFIG" --device cuda \
  --epochs 120 --draws 320 --lr 0.0003 --patience 20 --accumulation 4 \
  --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 \
  --global-checkpoint "$GLOBAL" --rigid-checkpoint "$RIGID" \
  --gate-checkpoint "$GATE" --gate-metrics "$GATE_METRICS" --bank "$BANK"
