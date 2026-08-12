#!/bin/csh -f

# Two seeds, strictly sequential. Each seed completes global -> interaction ->
# deformation before the next seed starts.
if ($#argv != 1) then
  echo "Usage: csh -f scripts/train_generic_boundaries.csh /absolute/path/to/realistic_1k"
  exit 2
endif

set DATASET = "$1"
set MANIFEST = data/manifests/external_force_v1.json
set GLOBAL_CONFIG = config/generic_boundary_default.json
set MEMORY_CONFIG = config/generic_boundary_memory.json
set RUN = runs/generic_boundary_kabsch_v1
set BANK = "$RUN/bank/training_bank.pt"
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python
setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"

if (! -d "$DATASET/objects") then
  echo "ERROR: realistic_1k dataset not found: $DATASET"
  exit 1
endif
if (! -f "$MANIFEST" || ! -f "$GLOBAL_CONFIG" || ! -f "$MEMORY_CONFIG") then
  echo "ERROR: run from the dino-mechanics-memory project root"
  exit 1
endif

mkdir -p "$RUN/global" "$RUN/interaction" "$RUN/deformation" "$RUN/bank"
if (! -f "$BANK") then
  echo "[`date`] Building shared training-only mixed mechanics bank"
  $PYTHON -m dino_mechanics_memory.cli build-bank \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$BANK" --seed 42
  if ($status != 0) exit 1
endif

foreach seed (42 123)
  echo "[`date`] Seed ${seed}: generic-boundary global + integrated Kabsch"
  $PYTHON -m dino_mechanics_memory.cli train shared-global \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$RUN/global/seed${seed}" --seed "$seed" \
    --config "$GLOBAL_CONFIG" --device cuda \
    --epochs 120 --draws 120 --lr 0.0002 --patience 20 --accumulation 4 \
    --global-com-weight 1.0 --global-rotation-weight 2.0 \
    --lr-plateau-patience 5 --lr-plateau-factor 0.5 --min-lr 0.000001
  if ($status != 0) exit 1

  echo "[`date`] Seed ${seed}: generic-boundary interaction"
  $PYTHON -m dino_mechanics_memory.cli train shared-interaction \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$RUN/interaction/seed${seed}" --seed "$seed" \
    --config "$GLOBAL_CONFIG" --device cuda \
    --global-checkpoint "$RUN/global/seed${seed}/best.pt" \
    --epochs 120 --draws 120 --lr 0.0002 --patience 20 --accumulation 4
  if ($status != 0) exit 1

  echo "[`date`] Seed ${seed}: generic-boundary Memory-first deformation"
  $PYTHON -m dino_mechanics_memory.cli train shared-memory-first \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$RUN/deformation/seed${seed}" --seed "$seed" \
    --config "$MEMORY_CONFIG" --device cuda \
    --global-checkpoint "$RUN/global/seed${seed}/best.pt" \
    --interaction-checkpoint "$RUN/interaction/seed${seed}/best.pt" \
    --bank "$BANK" \
    --epochs 120 --draws 120 --lr 0.0002 --patience 20 --accumulation 4
  if ($status != 0) exit 1
  echo "[`date`] Seed $seed completed all three stages"
end

echo "[`date`] Two-seed generic-boundary pipeline complete"
