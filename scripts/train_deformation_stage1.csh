#!/bin/csh -f

# Reproduce or resume the retained Stage-1 deformation checkpoint. The second
# argument permits an isolated output directory without changing the contract.
if ($#argv > 2) then
  echo "Usage: csh -f scripts/train_deformation_stage1.csh [dataset_root] [output]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv >= 1) set DATASET = "$1"
set OUTPUT = "runs/deformation_direction_curriculum_v1/stage1_direction/seed42"
if ($#argv == 2) set OUTPUT = "$2"

set MANIFEST = "data/manifests/deformation_pure_cohorts_v1_candidate.json"
set CONFIG = "config/deformation_stage1_v1.json"
set RIGID = "runs/official_rigid_multiboundary_v2"
set INTERACTION = "runs/deformation_single0_multimean_v1/interaction/seed42/best.pt"
set BANK = "runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt"
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach ROOT (realistic_1k v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end

foreach INPUT ("$MANIFEST" "$CONFIG" "$INTERACTION" "$BANK" "$RIGID/global/seed42/best.pt" "$RIGID/linear_contact/seed42/best.pt" "$RIGID/angular_contact/seed42/best.pt")
  if (! -f "$INPUT") then
    echo "ERROR: required Stage-1 input missing: $INPUT"
    exit 1
  endif
end

if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
  echo "ERROR: best.pt exists without latest.pt; refusing unsafe resume"
  exit 1
endif

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"

$PYTHON -m dino_mechanics_memory.cli train deformation-stage1 \
  --dataset "$DATASET" --manifest "$MANIFEST" --output "$OUTPUT" \
  --seed 42 --config "$CONFIG" --device cuda \
  --epochs 24 --draws 320 --lr 0.0003 --patience 12 --accumulation 4 \
  --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 \
  --global-checkpoint "$RIGID/global/seed42/best.pt" \
  --linear-checkpoint "$RIGID/linear_contact/seed42/best.pt" \
  --angular-checkpoint "$RIGID/angular_contact/seed42/best.pt" \
  --interaction-checkpoint "$INTERACTION" --bank "$BANK"

if ($status != 0) exit 1
echo "Stage-1 deformation complete: $OUTPUT/best.pt"
