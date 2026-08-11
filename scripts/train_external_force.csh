#!/bin/csh -f

# Two-seed end-to-end training on the selected realistic_1k impulse cohort.
# Usage: csh -f scripts/train_external_force.csh /absolute/path/to/realistic_1k

if ($#argv != 1) then
  echo "Usage: csh -f scripts/train_external_force.csh /absolute/path/to/realistic_1k"
  exit 2
endif

set DATASET = "$1"
set MANIFEST = data/manifests/external_force_v1.json
set DEFAULT_CONFIG = config/external_force_default.json
set MEMORY_CONFIG = config/external_force_memory.json
set RUNS = runs/external_force_geodesic_v1
set GLOBAL_RUNS = "$RUNS/global"
set INTERACTION_RUNS = "$RUNS/interaction"
set MEMORY_RUNS = "$RUNS/deformation"
set BANK = "$RUNS/bank/training_bank.pt"
set PIPELINE_START = `date +%s`

if (-x .venv/bin/python) then
  set PYTHON = .venv/bin/python
else
  if ($?CONDA_PREFIX) then
    if (-x "$CONDA_PREFIX/bin/python") then
      set PYTHON = "$CONDA_PREFIX/bin/python"
    else
      set PYTHON = python
    endif
  else
    set PYTHON = python
  endif
endif

if (! -d "$DATASET/objects") then
  echo "ERROR: realistic_1k dataset not found: $DATASET"
  exit 1
endif
if (! -f "$MANIFEST" || ! -f "$DEFAULT_CONFIG" || ! -f "$MEMORY_CONFIG") then
  echo "ERROR: run this script from the dino-mechanics-memory project root"
  exit 1
endif

mkdir -p "$GLOBAL_RUNS" "$INTERACTION_RUNS" "$MEMORY_RUNS" "$RUNS/bank"
if ($status != 0) exit 1
setenv PYTHONPATH "src"
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"

which nvidia-smi >& /dev/null
if ($status == 0) then
  set FREE_MIB = `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | head -1`
  if ($FREE_MIB < 6144) then
    echo "ERROR: GPU 0 has only ${FREE_MIB} MiB free; leave at least 6144 MiB free."
    nvidia-smi
    exit 1
  endif
endif

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

if (! -f "$BANK") then
  echo "[`date`] Building 80-soft / 40-rigid training-only mechanics bank"
  $PYTHON -m dino_mechanics_memory.cli build-bank \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$BANK" --seed 42
  if ($status != 0) exit 1
endif

foreach seed (42 123)
  set SEED_START = `date +%s`
  echo "[`date`] Training external-force shared global physics seed $seed"
  $PYTHON -m dino_mechanics_memory.cli train shared-global \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$GLOBAL_RUNS/seed${seed}" --seed "$seed" \
    --config "$DEFAULT_CONFIG" --device cuda \
    --epochs 120 --draws 120 --lr 0.0002 --patience 20 --accumulation 4 \
    --global-com-weight 1.0 --global-rotation-weight 2.0 \
    --lr-plateau-patience 5 --lr-plateau-factor 0.5 --min-lr 0.000001
  if ($status != 0) exit 1

  echo "[`date`] Training external-force causal interaction seed $seed"
  $PYTHON -m dino_mechanics_memory.cli train shared-interaction \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$INTERACTION_RUNS/seed${seed}" --seed "$seed" \
    --config "$DEFAULT_CONFIG" --device cuda \
    --global-checkpoint "$GLOBAL_RUNS/seed${seed}/best.pt" \
    --epochs 120 --draws 120 --lr 0.0002 --patience 20 --accumulation 4
  if ($status != 0) exit 1

  echo "[`date`] Training external-force Memory-first deformation seed $seed"
  $PYTHON -m dino_mechanics_memory.cli train shared-memory-first \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$MEMORY_RUNS/seed${seed}" --seed "$seed" \
    --config "$MEMORY_CONFIG" --device cuda \
    --global-checkpoint "$GLOBAL_RUNS/seed${seed}/best.pt" \
    --interaction-checkpoint "$INTERACTION_RUNS/seed${seed}/best.pt" \
    --bank "$BANK" \
    --epochs 120 --draws 120 --lr 0.0002 --patience 20 --accumulation 4
  if ($status != 0) exit 1

  set NOW = `date +%s`
  @ SEED_SECONDS = $NOW - $SEED_START
  @ TOTAL_SECONDS = $NOW - $PIPELINE_START
  @ SEED_MINUTES = $SEED_SECONDS / 60
  @ TOTAL_MINUTES = $TOTAL_SECONDS / 60
  echo "[`date`] Seed $seed end-to-end complete: ${SEED_MINUTES} minutes; pipeline elapsed ${TOTAL_MINUTES} minutes"
  if ($seed == 42) then
    @ PROJECTED_MINUTES = $TOTAL_MINUTES + $SEED_MINUTES
    echo "[`date`] Two-seed projection from seed 42 throughput: ${PROJECTED_MINUTES} minutes (11-hour budget: 660 minutes)"
    if ($PROJECTED_MINUTES > 660) then
      echo "WARNING: measured seed-42 throughput projects beyond the 11-hour budget; seed 123 will still continue."
    endif
  endif
end

echo "[`date`] External-force Memory-first training complete"
