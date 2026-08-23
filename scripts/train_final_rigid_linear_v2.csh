#!/bin/csh -f

# Resumable V3 linear-only rigid expert. Seeds run sequentially.
if ($#argv > 2) then
  echo "Usage: csh -f scripts/train_final_rigid_linear_v2.csh [dataset_root] [42|123|all]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set REQUESTED = 42
if ($#argv >= 1) set DATASET = "$1"
if ($#argv == 2) set REQUESTED = "$2"
if ("$REQUESTED" != "all" && "$REQUESTED" != "42" && "$REQUESTED" != "123") exit 2
set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set CONFIG = config/rigid_multiboundary_v2.json
set GLOBAL_RUN = runs/official_rigid_multiboundary_v2/global
set RUN = runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
set SEEDS = (42 123)
if ("$REQUESTED" != "all") set SEEDS = ($REQUESTED)

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1
foreach SEED ($SEEDS)
  set GLOBAL = "$GLOBAL_RUN/seed${SEED}/best.pt"
  set OUTPUT = "$RUN/seed${SEED}"
  if (! -f "$GLOBAL") then
    echo "ERROR: frozen global checkpoint missing: $GLOBAL"
    exit 1
  endif
  mkdir -p "$OUTPUT"
  if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
    echo "ERROR: best.pt exists without resumable latest.pt: $OUTPUT"
    exit 1
  endif
  if (! -e "$OUTPUT/complete.json") then
    $PYTHON scripts/train_final_rigid_linear_v2.py --dataset "$DATASET" \
      --manifest "$MANIFEST" --config "$CONFIG" --global-checkpoint "$GLOBAL" \
      --output "$OUTPUT" --seed "$SEED" --device cuda --epochs 150 \
      --draws 120 --lr 0.0003 --patience 20
    if ($status != 0) exit 1
  endif
  $PYTHON scripts/evaluate_final_rigid_linear_v2.py --dataset "$DATASET" \
    --manifest "$MANIFEST" --config "$CONFIG" --global-checkpoint "$GLOBAL" \
    --corrector-checkpoint "$OUTPUT/best.pt" \
    --output "$OUTPUT/validation_metrics.json" --device cuda
  if ($status != 0) exit 1
end
