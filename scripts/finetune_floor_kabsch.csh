#!/bin/csh -f

if ($#argv != 1) then
  echo "Usage: csh -f scripts/finetune_floor_kabsch.csh /absolute/path/to/realistic_1k"
  exit 2
endif

set DATASET = "$1"
set GLOBAL = runs/external_force_geodesic_v1/global/seed42/best.pt
set KABSCH = runs/rotation_kabsch_fast_v1/seed42/best.pt
set OUTPUT = runs/floor_aware_kabsch_v1/seed42
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"

if (! -d "$DATASET/objects") then
  echo "ERROR: realistic_1k dataset not found: $DATASET"
  exit 1
endif
if (! -f "$GLOBAL") then
  echo "ERROR: matching seed-42 global checkpoint not found: $GLOBAL"
  exit 1
endif
if (! -f "$KABSCH") then
  echo "ERROR: seed-42 Kabsch checkpoint not found: $KABSCH"
  exit 1
endif

$PYTHON scripts/finetune_floor_kabsch.py \
  --dataset "$DATASET" \
  --manifest data/manifests/external_force_v1.json \
  --config config/external_force_default.json \
  --global-checkpoint "$GLOBAL" \
  --kabsch-checkpoint "$KABSCH" \
  --output "$OUTPUT" --seed 42 --device cuda \
  --epochs 20 --draws 120 --lr 0.00005 --patience 6 \
  --gap-weight 1.0 --penetration-weight 2.0 \
  --contact-velocity-weight 0.25
exit $status
