#!/bin/csh -f

# Train fresh rest-aware linear and angular correctors over a frozen global model.
if ($#argv > 2) then
  echo "Usage: csh -f scripts/train_rigid_contact_rest_from_global.csh [dataset_root] [seed]"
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

set SOURCE = runs/official_rigid_multiboundary_v2
set OUTPUT = runs/official_rigid_multiboundary_v2_contact_rest_fresh_v1
set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set CONFIG = config/rigid_multiboundary_v2.json
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
set GLOBAL = "$SOURCE/global/seed${SEED}/best.pt"
set LINEAR = "$OUTPUT/linear_contact/seed${SEED}"
set ANGULAR = "$OUTPUT/angular_contact/seed${SEED}"
if (! -e "$GLOBAL") then
  echo "ERROR: frozen global checkpoint missing: $GLOBAL"
  exit 1
endif
setenv PYTHONPATH src
mkdir -p "$LINEAR" "$ANGULAR"

# No --initialize-from: the linear corrector begins from its deterministic
# zero-output/random hidden-layer initialization.
$PYTHON scripts/train_contact_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --output "$LINEAR" \
  --seed "$SEED" --device cuda --epochs 150 --draws 120 \
  --lr 0.0003 --patience 20
if ($status != 0) exit 1
$PYTHON scripts/evaluate_contact_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --corrector-checkpoint "$LINEAR/best.pt" \
  --output "$LINEAR/credibility_metrics.json" --device cuda
if ($status != 0) exit 1

# The angular corrector is also fresh and uses only the newly trained linear
# checkpoint plus the same frozen global checkpoint.
$PYTHON scripts/train_angular_contact_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --linear-checkpoint "$LINEAR/best.pt" \
  --output "$ANGULAR" --seed "$SEED" --device cuda \
  --epochs 150 --draws 120 --lr 0.0003 --patience 20
if ($status != 0) exit 1
$PYTHON scripts/evaluate_angular_contact_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --linear-checkpoint "$LINEAR/best.pt" \
  --angular-checkpoint "$ANGULAR/best.pt" \
  --output "$ANGULAR/rotation_metrics.json" --device cuda
if ($status != 0) exit 1

echo "Fresh contact-rest correctors complete for seed ${SEED}: $OUTPUT"
