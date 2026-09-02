#!/bin/csh -f

# Top-k and DINO retrieval ablation for the selected v4 deformation system.
#
#   A. initialization-matched top-1 vs top-3 training arms (fresh seed-42 weights)
#   B. fixed-checkpoint DINO retrieval interventions on the selected checkpoint
#
# Part A dominates the cost and defaults to the reduced "light" budget; both
# arms always share whichever budget is chosen, so it is never a confound.
#
# The selected checkpoint, its bank and the manifest are read-only inputs; every
# new artifact is written under runs/topk_dino_retrieval_ablation_v1/. The
# sealed test split is never opened.
if ($#argv > 3) then
  echo "Usage: csh -f scripts/run_topk_dino_retrieval_ablation_v1.csh [dataset_root] [output] [budget]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv >= 1) set DATASET = "$1"
set OUTPUT = "runs/topk_dino_retrieval_ablation_v1"
if ($#argv >= 2) set OUTPUT = "$2"
# "light" trains both arms on a reduced but matched budget: the production
# recipe capped at 40 epochs, about 90 minutes per arm. "full" is the whole
# production recipe, about four hours per arm.
set BUDGET = "light"
if ($#argv == 3) set BUDGET = "$3"
if ("$BUDGET" != "light" && "$BUDGET" != "full") then
  echo "ERROR: budget must be light or full, not $BUDGET"
  exit 2
endif
set MANIFEST = "data/manifests/deformation_pure_cohorts_v1_candidate.json"
set CONFIG = "config/deformation_stage1_v1.json"
set GLOBAL = "runs/official_rigid_multiboundary_v2/global/seed42/best.pt"
set RIGID = "runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt"
set GATE = "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/best.pt"
set GATE_METRICS = "runs/material_routed_contact_dino_gate_v3/material_gate/seed42/metrics.json"
set BANK = "runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt"
set SELECTED = "runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt"
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

if (! -d "$DATASET") then
  echo "ERROR: dataset root missing: $DATASET"
  exit 1
endif
foreach INPUT ($MANIFEST $CONFIG $GLOBAL $RIGID $GATE $GATE_METRICS $BANK $SELECTED)
  if (! -f "$INPUT") then
    echo "ERROR: required input missing: $INPUT"
    exit 1
  endif
end
mkdir -p "$OUTPUT"
setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"

$PYTHON scripts/run_topk_dino_retrieval_ablation_v1.py \
  --dataset "$DATASET" --output "$OUTPUT" \
  --seed 42 --device cuda --budget "$BUDGET"
exit $status
