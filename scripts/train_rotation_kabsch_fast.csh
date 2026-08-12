#!/bin/csh -f

if ($#argv != 1) then
  echo "Usage: csh -f scripts/train_rotation_kabsch_fast.csh /absolute/path/to/realistic_1k"
  exit 2
endif

set DATASET = "$1"
set RUN = runs/external_force_geodesic_v1
if (-d runs/deformation/external_force_geodesic_v1) set RUN = runs/deformation/external_force_geodesic_v1
set OUTPUT = runs/rotation_kabsch_fast_v1
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
setenv PYTHONPATH src
mkdir -p "$OUTPUT"

foreach seed (42 123)
  echo "[`date`] Frozen-COM weighted-Kabsch rotation seed $seed"
  $PYTHON scripts/train_rotation_kabsch.py \
    --dataset "$DATASET" --manifest data/manifests/external_force_v1.json \
    --config config/external_force_default.json \
    --global-checkpoint "$RUN/global/seed${seed}/best.pt" \
    --output "$OUTPUT/seed${seed}" --seed "$seed" --device cuda \
    --epochs 30 --draws 120 --lr 0.0003 --patience 8
  if ($status != 0) exit 1
end

echo "[`date`] Two-seed weighted-Kabsch rotation MVP complete"
