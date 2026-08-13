#!/bin/csh -f

if ($#argv < 1 || $#argv > 2) then
  echo "Usage: csh -f scripts/train_angular_contact_mvp.csh /absolute/path/to/realistic_1k [seed]"
  exit 2
endif
set DATASET = "$1"
set SEED = 42
if ($#argv == 2) set SEED = "$2"
set GLOBAL = runs/generic_boundary_kabsch_v1/global/seed${SEED}/best.pt
set LINEAR = runs/gaussian_contact_corrector_v1/seed${SEED}/best.pt
set OUTPUT = runs/angular_contact_corrector_v1/seed${SEED}
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
if (! -f "$GLOBAL" || ! -f "$LINEAR") then
  echo "ERROR: missing matching global or linear contact checkpoint for seed $SEED"
  exit 1
endif
mkdir -p "$OUTPUT"
$PYTHON scripts/train_angular_contact_corrector.py \
  --dataset "$DATASET" --manifest data/manifests/external_force_v1.json \
  --config config/generic_boundary_default.json \
  --global-checkpoint "$GLOBAL" --linear-checkpoint "$LINEAR" \
  --output "$OUTPUT" --seed "$SEED" --device cuda \
  --epochs 35 --draws 120 --lr 0.0003 --patience 8
if ($status != 0) exit 1
$PYTHON scripts/evaluate_angular_contact_corrector.py \
  --dataset "$DATASET" --manifest data/manifests/external_force_v1.json \
  --config config/generic_boundary_default.json \
  --global-checkpoint "$GLOBAL" --linear-checkpoint "$LINEAR" \
  --angular-checkpoint "$OUTPUT/best.pt" \
  --output "$OUTPUT/rotation_metrics.json" --device cuda
