#!/bin/csh -f

if ($#argv != 1) then
  echo "Usage: csh -f scripts/train_contact_corrector_mvp.csh /absolute/path/to/realistic_1k"
  exit 2
endif

set DATASET = "$1"
set BASELINE = runs/generic_boundary_kabsch_v1/global
set OUTPUT = runs/gaussian_contact_corrector_v1
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$OUTPUT"

foreach seed (42 123)
  if (! -f "$BASELINE/seed${seed}/best.pt") then
    echo "ERROR: missing frozen baseline $BASELINE/seed${seed}/best.pt"
    exit 1
  endif
  echo "[`date`] Gaussian contact corrector seed $seed"
  $PYTHON scripts/train_contact_corrector.py \
    --dataset "$DATASET" --manifest data/manifests/external_force_v1.json \
    --config config/generic_boundary_default.json \
    --global-checkpoint "$BASELINE/seed${seed}/best.pt" \
    --output "$OUTPUT/seed${seed}" --seed "$seed" --device cuda \
    --epochs 35 --draws 120 --lr 0.0003 --patience 8
  if ($status != 0) exit 1
  $PYTHON scripts/evaluate_contact_corrector.py \
    --dataset "$DATASET" --manifest data/manifests/external_force_v1.json \
    --config config/generic_boundary_default.json \
    --global-checkpoint "$BASELINE/seed${seed}/best.pt" \
    --corrector-checkpoint "$OUTPUT/seed${seed}/best.pt" \
    --output "$OUTPUT/seed${seed}/credibility_metrics.json" --device cuda
  if ($status != 0) exit 1
end

echo "[`date`] Two-seed Gaussian contact corrector MVP complete"
