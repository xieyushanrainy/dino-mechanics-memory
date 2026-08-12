#!/bin/csh -f

if ($#argv != 1) then
  echo "Usage: csh -f scripts/train_prospective_contact_ablation.csh /absolute/path/to/realistic_1k"
  exit 2
endif

set DATASET = "$1"
set BASE = runs/external_force_geodesic_v1
set KABSCH = runs/rotation_kabsch_fast_v1
set RUN = runs/prospective_contact_ablation_v1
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
  set GLOBAL = "$BASE/global/seed${seed}/best.pt"
  set ROTATION = "$KABSCH/seed${seed}/best.pt"
  set CONTACT = "$RUN/predictor/seed${seed}/best.pt"
  if (! -f "$GLOBAL" || ! -f "$ROTATION") then
    echo "ERROR: missing matching seed-$seed global or Kabsch checkpoint"
    exit 1
  endif

  echo "[`date`] Prospective contact pretraining seed $seed"
  $PYTHON scripts/train_prospective_contact.py \
    --dataset "$DATASET" --manifest data/manifests/external_force_v1.json \
    --config config/external_force_default.json --global-checkpoint "$GLOBAL" \
    --output "$RUN/predictor/seed${seed}" --seed "$seed" --device cuda \
    --epochs 15 --draws 120 --lr 0.0003 --patience 5
  if ($status != 0) exit 1

  foreach condition (control contact)
    echo "[`date`] Matched $condition motion adapter seed $seed"
    $PYTHON scripts/train_prospective_motion.py \
      --dataset "$DATASET" --manifest data/manifests/external_force_v1.json \
      --config config/external_force_default.json --global-checkpoint "$GLOBAL" \
      --kabsch-checkpoint "$ROTATION" --contact-checkpoint "$CONTACT" \
      --condition "$condition" --output "$RUN/$condition/seed${seed}" \
      --seed "$seed" --device cuda --epochs 20 --draws 120 \
      --lr 0.0001 --patience 6
    if ($status != 0) exit 1
  end
end

echo "[`date`] Prospective-contact two-seed matched ablation complete"
