#!/bin/csh -f

# Fine-tune completed rigid correctors for contact rest and support consistency.
if ($#argv > 2) then
  echo "Usage: csh -f scripts/finetune_rigid_contact_rest.csh [dataset_root] [seed]"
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
set OUTPUT = runs/official_rigid_multiboundary_v2_rest_v1
set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set CONFIG = config/rigid_multiboundary_v2.json
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
set GLOBAL = "$SOURCE/global/seed${SEED}/best.pt"
set OLD_LINEAR = "$SOURCE/linear_contact/seed${SEED}/best.pt"
set OLD_ANGULAR = "$SOURCE/angular_contact/seed${SEED}/best.pt"
set LINEAR = "$OUTPUT/linear_contact/seed${SEED}"
set ANGULAR = "$OUTPUT/angular_contact/seed${SEED}"
if (! -e "$GLOBAL" || ! -e "$OLD_LINEAR" || ! -e "$OLD_ANGULAR") then
  echo "ERROR: source checkpoints for seed ${SEED} are incomplete"
  exit 1
endif
setenv PYTHONPATH src
mkdir -p "$LINEAR" "$ANGULAR"

$PYTHON scripts/train_contact_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --initialize-from "$OLD_LINEAR" \
  --output "$LINEAR" --seed "$SEED" --device cuda \
  --epochs 60 --draws 120 --lr 0.00005 --patience 12
if ($status != 0) exit 1
$PYTHON scripts/evaluate_contact_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --corrector-checkpoint "$LINEAR/best.pt" \
  --output "$LINEAR/credibility_metrics.json" --device cuda
if ($status != 0) exit 1

$PYTHON scripts/train_angular_contact_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --linear-checkpoint "$LINEAR/best.pt" \
  --initialize-from "$OLD_ANGULAR" --output "$ANGULAR" \
  --seed "$SEED" --device cuda --epochs 60 --draws 120 \
  --lr 0.00003 --patience 12
if ($status != 0) exit 1
$PYTHON scripts/evaluate_angular_contact_corrector.py \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$GLOBAL" --linear-checkpoint "$LINEAR/best.pt" \
  --angular-checkpoint "$ANGULAR/best.pt" \
  --output "$ANGULAR/rotation_metrics.json" --device cuda
if ($status != 0) exit 1

echo "Contact-rest fine-tuning complete for seed ${SEED}: $OUTPUT"
