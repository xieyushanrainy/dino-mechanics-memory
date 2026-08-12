#!/bin/csh -f

if ($#argv != 1) then
  echo "Usage: csh -f scripts/train_floor_boundary_graph.csh /absolute/path/to/realistic_1k"
  exit 2
endif

set DATASET = "$1"
set GLOBAL_RUN = runs/external_force_geodesic_v1/global
set KABSCH_RUN = runs/rotation_kabsch_fast_v1
set RUN = runs/floor_boundary_graph_v1
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"

if (! -d "$DATASET/objects") then
  echo "ERROR: realistic_1k dataset not found: $DATASET"
  exit 1
endif
mkdir -p "$RUN"

foreach seed (42 123)
  set GLOBAL = "$GLOBAL_RUN/seed${seed}/best.pt"
  set KABSCH = "$KABSCH_RUN/seed${seed}/best.pt"
  if (! -f "$GLOBAL" || ! -f "$KABSCH") then
    echo "ERROR: missing matching seed-$seed global or Kabsch checkpoint"
    exit 1
  endif
  foreach condition (control boundary)
    echo "[`date`] Floor-boundary $condition seed $seed"
    $PYTHON scripts/train_floor_boundary_graph.py \
      --dataset "$DATASET" \
      --manifest data/manifests/external_force_v1.json \
      --config config/external_force_default.json \
      --global-checkpoint "$GLOBAL" --kabsch-checkpoint "$KABSCH" \
      --condition "$condition" --output "$RUN/$condition/seed${seed}" \
      --seed "$seed" --device cuda --epochs 25 --draws 120 \
      --lr 0.0001 --patience 7
    if ($status != 0) exit 1
  end
end

echo "[`date`] Two-seed explicit floor-boundary matched ablation complete"
