#!/bin/csh -f

# CUDA lab launcher for the isolated rigid interaction/contact pilot.
# This reads the selected frozen seed-42 trunk and V3 contact checkpoint but
# writes only to the experiment output directory.
if ($#argv > 2) then
  echo "Usage: csh -f experiments/rigid_interaction_contact_pilot_v1/train_lab.csh [dataset_root] [output]"
  exit 2
endif

if (! -f pyproject.toml || ! -f requirements-lab.txt) then
  echo "ERROR: run this script from the dino-mechanics-memory project root"
  exit 1
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv >= 1) set DATASET = "$1"
set OUTPUT = "runs/rigid_interaction_contact_pilot_v1/seed42"
if ($#argv == 2) set OUTPUT = "$2"

set MANIFEST = "data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "config/rigid_multiboundary_v2.json"
set GLOBAL = "runs/official_rigid_multiboundary_v2/global/seed42/best.pt"
set CURRENT = "runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt"
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

if (! -d "$DATASET") then
  echo "ERROR: dataset directory missing: $DATASET"
  exit 1
endif
foreach INPUT ($MANIFEST $CONFIG $GLOBAL $CURRENT)
  if (! -f "$INPUT") then
    echo "ERROR: required input missing: $INPUT"
    exit 1
  endif
end
if (-e "$OUTPUT/best.pt" || -e "$OUTPUT/result.json") then
  echo "ERROR: refusing to overwrite an existing pilot result: $OUTPUT"
  echo "Choose a new output directory as the second argument."
  exit 1
endif

setenv PYTHONPATH src:scripts:.
setenv PYTHONUNBUFFERED 1
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"

$PYTHON -c 'import sys, torch; print(f"torch={torch.__version__} cuda_runtime={torch.version.cuda} cuda_available={torch.cuda.is_available()}"); print(f"gpu={torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "ERROR: CUDA GPU is unavailable"); sys.exit(0 if torch.cuda.is_available() else 1)'
if ($status != 0) exit 1

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

mkdir -p "$OUTPUT"
$PYTHON -m experiments.rigid_interaction_contact_pilot_v1.pilot \
  --dataset "$DATASET" \
  --manifest "$MANIFEST" \
  --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" \
  --current-corrector-checkpoint "$CURRENT" \
  --output "$OUTPUT" \
  --seed 42 --device cuda \
  --train-uids 32 \
  --train-rollouts-per-environment 1 \
  --validation-rollouts-per-environment 2 \
  --epochs 40 --learning-rate 0.0003 --patience 10
exit $status
