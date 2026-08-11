#!/bin/csh -f

# Three-seed training on the selected realistic_1k impulse cohort.
# Usage: csh -f scripts/train_external_force.csh /absolute/path/to/realistic_1k

if ($#argv != 1) then
  echo "Usage: csh -f scripts/train_external_force.csh /absolute/path/to/realistic_1k"
  exit 2
endif

set DATASET = "$1"
set MANIFEST = data/manifests/external_force_v1.json
set DEFAULT_CONFIG = config/external_force_default.json
set MEMORY_CONFIG = config/external_force_memory.json
set RUNS = runs/external_force_v1
set GLOBAL_RUNS = "$RUNS/global"
set INTERACTION_RUNS = "$RUNS/interaction"
set MEMORY_RUNS = "$RUNS/deformation"
set BANK = "$RUNS/bank/training_bank.pt"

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
  if ($FREE_MIB < 12288) then
    echo "ERROR: GPU 0 has only ${FREE_MIB} MiB free; leave at least 12288 MiB free."
    nvidia-smi
    exit 1
  endif
endif

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

foreach seed (42 123 456)
  echo "[`date`] Training external-force shared global physics seed $seed"
  $PYTHON -m dino_mechanics_memory.cli train shared-global \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$GLOBAL_RUNS/seed${seed}" --seed "$seed" \
    --config "$DEFAULT_CONFIG" --device cuda \
    --epochs 120 --draws 120 --lr 0.0002 --patience 20 --accumulation 4 \
    --lr-plateau-patience 5 --lr-plateau-factor 0.5 --min-lr 0.000001
  if ($status != 0) exit 1
end

foreach seed (42 123 456)
  echo "[`date`] Training external-force causal interaction seed $seed"
  $PYTHON -m dino_mechanics_memory.cli train shared-interaction \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$INTERACTION_RUNS/seed${seed}" --seed "$seed" \
    --config "$DEFAULT_CONFIG" --device cuda \
    --global-checkpoint "$GLOBAL_RUNS/seed${seed}/best.pt" \
    --epochs 120 --draws 120 --lr 0.0002 --patience 20 --accumulation 4
  if ($status != 0) exit 1
end

if (! -f "$BANK") then
  echo "[`date`] Building 80-soft / 40-rigid training-only mechanics bank"
  $PYTHON -m dino_mechanics_memory.cli build-bank \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --output "$BANK" --seed 42
  if ($status != 0) exit 1
endif

foreach seed (42 123 456)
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
end

echo "[`date`] External-force Memory-first training complete"
