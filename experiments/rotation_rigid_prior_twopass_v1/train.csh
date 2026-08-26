#!/bin/csh -f

# Isolated from-scratch experiment. This launcher never reads or writes an
# existing selected checkpoint directory.
if ($#argv > 2) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/train.csh [dataset_root] [42|123|all]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set REQUESTED = 42
if ($#argv >= 1) set DATASET = "$1"
if ($#argv == 2) set REQUESTED = "$2"
if ("$REQUESTED" != "all" && "$REQUESTED" != "42" && "$REQUESTED" != "123") exit 2
set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set CONFIG = experiments/rotation_rigid_prior_twopass_v1/config.json
set RUN = runs/rotation_rigid_prior_twopass_physical_v1
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
setenv PYTHONPATH src:.
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
set SEEDS = (42 123)
if ("$REQUESTED" != "all") set SEEDS = ($REQUESTED)

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1
foreach SEED ($SEEDS)
  set OUTPUT = "$RUN/seed${SEED}"
  mkdir -p "$OUTPUT"
  if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
    echo "ERROR: best.pt exists without resumable latest.pt: $OUTPUT"
    exit 1
  endif
  if (! -e "$OUTPUT/complete.json") then
    $PYTHON -m experiments.rotation_rigid_prior_twopass_v1.train \
      --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
      --output "$OUTPUT" --seed "$SEED" --device cuda \
      --epochs 300 --draws 120 --lr 0.0002 --patience 30 --accumulation 4
    if ($status != 0) exit 1
  endif
  $PYTHON -m experiments.rotation_rigid_prior_twopass_v1.evaluate \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --checkpoint "$OUTPUT/best.pt" \
    --output "$OUTPUT/validation_metrics.json" --device cuda
  if ($status != 0) exit 1
end
