#!/bin/csh -f

# Standalone rigidity-gate ablation. Does not require a deformation checkpoint.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_rigidity_gate_v1.csh [absolute/path/to/new_datasets]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv == 1) set DATASET = "$1"
set MANIFEST = data/manifests/deformation_pure_cohorts_v1_candidate.json
set CONFIG = config/deformation_single0_oracle_gate_v1.json
set RIGID = runs/official_rigid_multiboundary_v2
set INTERACTION = runs/deformation_single0_multimean_v1/interaction/seed42/best.pt
set RUN = runs/rigidity_gate_v1
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach ROOT (realistic_1k v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end
foreach INPUT ("$MANIFEST" "$CONFIG" "$INTERACTION" "$RIGID/global/seed42/best.pt" "$RIGID/linear_contact/seed42/best.pt" "$RIGID/angular_contact/seed42/best.pt")
  if (! -f "$INPUT") then
    echo "ERROR: required frozen input missing: $INPUT"
    exit 1
  endif
end

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$RUN"
$PYTHON scripts/train_rigidity_gate_v1.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --output "$RUN" --cache "$RUN/frozen_features.pt" --device cuda \
  --seed 42 --epochs 100 --patience 15 --batch-size 64 --lr 0.0003 \
  --global-checkpoint "$RIGID/global/seed42/best.pt" \
  --linear-checkpoint "$RIGID/linear_contact/seed42/best.pt" \
  --angular-checkpoint "$RIGID/angular_contact/seed42/best.pt" \
  --interaction-checkpoint "$INTERACTION"
if ($status != 0) exit 1
echo "Rigidity-gate experiment complete: $RUN/summary.json"
