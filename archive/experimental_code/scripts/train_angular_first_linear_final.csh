#!/bin/csh -f

if ($#argv > 2) then
  echo "Usage: csh -f scripts/train_angular_first_linear_final.csh [dataset_root] [seed]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set SEED = 42
if ($#argv >= 1) set DATASET = "$1"
if ($#argv == 2) set SEED = "$2"
foreach ROOT (realistic_1k realistic_1k_cube_colliders v4_resimulation_runs_150_packaged v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end
set GLOBAL = "runs/official_rigid_multiboundary_v2/global/seed${SEED}/best.pt"
set RUN = runs/official_rigid_multiboundary_v2_angular_first_linear_final_v1
set ANGULAR = "$RUN/angular_first/seed${SEED}"
set LINEAR = "$RUN/final_linear/seed${SEED}"
set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set CONFIG = config/rigid_multiboundary_v2.json
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
if (! -e "$GLOBAL") then
  echo "ERROR: frozen official global checkpoint missing: $GLOBAL"
  exit 1
endif
setenv PYTHONPATH src
mkdir -p "$ANGULAR" "$LINEAR"

$PYTHON scripts/train_angular_first_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --output "$ANGULAR" --seed "$SEED" \
  --device cuda --epochs 150 --draws 120 --lr 0.0003 --patience 20
if ($status != 0) exit 1

$PYTHON scripts/train_final_linear_rest_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --angular-checkpoint "$ANGULAR/best.pt" \
  --output "$LINEAR" --seed "$SEED" --device cuda \
  --epochs 150 --draws 120 --lr 0.0003 --patience 20
if ($status != 0) exit 1

$PYTHON scripts/evaluate_angular_first_linear_final.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --angular-checkpoint "$ANGULAR/best.pt" \
  --linear-checkpoint "$LINEAR/best.pt" \
  --output "$RUN/seed${SEED}_validation_metrics.json" --device cuda
if ($status != 0) exit 1
echo "Angular-first/final-linear run complete: $RUN seed ${SEED}"
