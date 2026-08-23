#!/bin/csh -f

# Official two-seed rigid-path pipeline. Each seed completes the selected
# global -> linear contact -> angular contact sequence before the next seed.
if ($#argv != 1) then
  echo "Usage: csh -f scripts/train_official_rigid_path.csh /absolute/path/to/realistic_1k"
  exit 2
endif

set DATASET = "$1"
set MANIFEST = data/manifests/external_force_v1.json
set CONFIG = config/generic_boundary_default.json
set RUN = runs/official_rigid_path_v1
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

if (! -d "$DATASET/objects") then
  echo "ERROR: realistic_1k dataset not found: $DATASET"
  exit 1
endif
if (! -f "$MANIFEST" || ! -f "$CONFIG") then
  echo "ERROR: run this launcher from the dino-mechanics-memory project root"
  exit 1
endif

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$RUN/global" "$RUN/linear_contact" "$RUN/angular_contact"
set TIMING = "$RUN/stage_timings.tsv"
echo "seed stage elapsed_seconds" >! "$TIMING"

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

foreach SEED (42 123)
  set GLOBAL = "$RUN/global/seed${SEED}"
  set LINEAR = "$RUN/linear_contact/seed${SEED}"
  set ANGULAR = "$RUN/angular_contact/seed${SEED}"
  if (-e "$GLOBAL/best.pt" || -e "$LINEAR/best.pt" || -e "$ANGULAR/best.pt") then
    echo "ERROR: seed ${SEED} output already exists under $RUN; refusing to overwrite an official run"
    exit 1
  endif

  echo "[`date`] Seed ${SEED}: global COM + integrated weighted Kabsch from scratch"
  set START = `date +%s`
  $PYTHON -m dino_mechanics_memory.cli train shared-global \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$GLOBAL" --seed "$SEED" --config "$CONFIG" --device cuda \
    --epochs 300 --draws 120 --lr 0.0002 --patience 30 --accumulation 4 \
    --global-com-weight 1.0 --global-rotation-weight 2.0 \
    --lr-plateau-patience 5 --lr-plateau-factor 0.5 --min-lr 0.000001
  if ($status != 0) exit 1
  set END = `date +%s`
  @ ELAPSED = $END - $START
  echo "$SEED global $ELAPSED" >> "$TIMING"

  echo "[`date`] Seed ${SEED}: frozen-global Gaussian linear contact correction"
  set START = `date +%s`
  $PYTHON scripts/train_contact_corrector.py \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$GLOBAL/best.pt" --output "$LINEAR" \
    --seed "$SEED" --device cuda \
    --epochs 150 --draws 120 --lr 0.0003 --patience 20
  if ($status != 0) exit 1
  $PYTHON scripts/evaluate_contact_corrector.py \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$GLOBAL/best.pt" \
    --corrector-checkpoint "$LINEAR/best.pt" \
    --output "$LINEAR/credibility_metrics.json" --device cuda
  if ($status != 0) exit 1
  set END = `date +%s`
  @ ELAPSED = $END - $START
  echo "$SEED linear_contact_and_evaluation $ELAPSED" >> "$TIMING"

  echo "[`date`] Seed ${SEED}: frozen-global/frozen-linear angular contact correction"
  set START = `date +%s`
  $PYTHON scripts/train_angular_contact_corrector.py \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$GLOBAL/best.pt" \
    --linear-checkpoint "$LINEAR/best.pt" --output "$ANGULAR" \
    --seed "$SEED" --device cuda \
    --epochs 150 --draws 120 --lr 0.0003 --patience 20
  if ($status != 0) exit 1
  $PYTHON scripts/evaluate_angular_contact_corrector.py \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$GLOBAL/best.pt" \
    --linear-checkpoint "$LINEAR/best.pt" \
    --angular-checkpoint "$ANGULAR/best.pt" \
    --output "$ANGULAR/rotation_metrics.json" --device cuda
  if ($status != 0) exit 1
  set END = `date +%s`
  @ ELAPSED = $END - $START
  echo "$SEED angular_contact_and_evaluation $ELAPSED" >> "$TIMING"
  echo "[`date`] Seed ${SEED}: official rigid path complete"
end

echo "[`date`] Official two-seed rigid-path training complete"
echo "Stage timings: $TIMING"
