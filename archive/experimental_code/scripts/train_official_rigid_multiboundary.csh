#!/bin/csh -f

# Sequential, resumable launcher for the frozen multi-boundary rigid-path run.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_official_rigid_multiboundary.csh [absolute/path/to/new_datasets]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv == 1) set DATASET = "$1"
set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set CONFIG = config/rigid_multiboundary_v2.json
set RUN = runs/official_rigid_multiboundary_v2
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach ROOT (realistic_1k realistic_1k_cube_colliders v4_resimulation_runs_150_packaged v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end
if (! -f "$MANIFEST" || ! -f "$CONFIG") then
  echo "ERROR: run this launcher from the dino-mechanics-memory project root"
  exit 1
endif

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$RUN/global" "$RUN/linear_contact" "$RUN/angular_contact"
set TIMING = "$RUN/stage_timings.tsv"
if (! -e "$TIMING") echo "seed stage elapsed_seconds" >! "$TIMING"

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

foreach SEED (42 123)
  set GLOBAL = "$RUN/global/seed${SEED}"
  set LINEAR = "$RUN/linear_contact/seed${SEED}"
  set ANGULAR = "$RUN/angular_contact/seed${SEED}"

  if (! -e "$GLOBAL/complete.json") then
    if (-e "$GLOBAL/best.pt" && ! -e "$GLOBAL/latest.pt") then
      echo "ERROR: global seed ${SEED} has best.pt but no latest.pt; refusing unsafe resume"
      exit 1
    endif
    set START = `date +%s`
    $PYTHON -m dino_mechanics_memory.cli train shared-global \
      --dataset "$DATASET" --manifest "$MANIFEST" --output "$GLOBAL" \
      --seed "$SEED" --config "$CONFIG" --device cuda \
      --epochs 300 --draws 120 --lr 0.0002 --patience 30 --accumulation 4 \
      --global-com-weight 1.0 --global-rotation-weight 2.0 \
      --lr-plateau-patience 5 --lr-plateau-factor 0.5 --min-lr 0.000001
    if ($status != 0) exit 1
    set END = `date +%s`; @ ELAPSED = $END - $START
    echo "$SEED global $ELAPSED" >> "$TIMING"
  else
    echo "seed ${SEED} global already complete; resuming with next stage"
  endif

  if (! -e "$LINEAR/complete.json") then
    if (-e "$LINEAR/best.pt" && ! -e "$LINEAR/latest.pt") then
      echo "ERROR: linear seed ${SEED} has best.pt but no latest.pt; refusing unsafe resume"
      exit 1
    endif
    set START = `date +%s`
    $PYTHON scripts/train_contact_corrector.py \
      --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
      --global-checkpoint "$GLOBAL/best.pt" --output "$LINEAR" \
      --seed "$SEED" --device cuda --epochs 150 --draws 120 --lr 0.0003 --patience 20
    if ($status != 0) exit 1
    if (! -e "$LINEAR/credibility_metrics.json") then
      $PYTHON scripts/evaluate_contact_corrector.py \
        --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
        --global-checkpoint "$GLOBAL/best.pt" --corrector-checkpoint "$LINEAR/best.pt" \
        --output "$LINEAR/credibility_metrics.json" --device cuda
      if ($status != 0) exit 1
    endif
    set END = `date +%s`; @ ELAPSED = $END - $START
    echo "$SEED linear_contact_and_evaluation $ELAPSED" >> "$TIMING"
  else
    echo "seed ${SEED} linear contact already complete; evaluation retained"
  endif

  if (! -e "$ANGULAR/complete.json") then
    if (-e "$ANGULAR/best.pt" && ! -e "$ANGULAR/latest.pt") then
      echo "ERROR: angular seed ${SEED} has best.pt but no latest.pt; refusing unsafe resume"
      exit 1
    endif
    set START = `date +%s`
    $PYTHON scripts/train_angular_contact_corrector.py \
      --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
      --global-checkpoint "$GLOBAL/best.pt" --linear-checkpoint "$LINEAR/best.pt" \
      --output "$ANGULAR" --seed "$SEED" --device cuda \
      --epochs 150 --draws 120 --lr 0.0003 --patience 20
    if ($status != 0) exit 1
    if (! -e "$ANGULAR/rotation_metrics.json") then
      $PYTHON scripts/evaluate_angular_contact_corrector.py \
        --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
        --global-checkpoint "$GLOBAL/best.pt" --linear-checkpoint "$LINEAR/best.pt" \
        --angular-checkpoint "$ANGULAR/best.pt" \
        --output "$ANGULAR/rotation_metrics.json" --device cuda
      if ($status != 0) exit 1
    endif
    set END = `date +%s`; @ ELAPSED = $END - $START
    echo "$SEED angular_contact_and_evaluation $ELAPSED" >> "$TIMING"
  else
    echo "seed ${SEED} angular contact already complete; evaluation retained"
  endif
end

echo "Official multi-boundary rigid path complete: $TIMING"
