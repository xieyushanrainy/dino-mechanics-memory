#!/bin/csh -f

# Resumable, paired Single-0 versus Multi-mean deformation experiment.
# Run from the repository root.  It never touches the frozen rigid v2 run.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_deformation_single0_multimean_v1.csh [absolute/path/to/new_datasets]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv == 1) set DATASET = "$1"
set MANIFEST = data/manifests/deformation_pure_cohorts_v1_candidate.json
set CONFIG = config/deformation_single0_multimean_v1.json
set RIGID = runs/official_rigid_multiboundary_v2
set RUN = runs/deformation_single0_multimean_v1
set SEED = 42
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach ROOT (realistic_1k v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end
foreach CHECKPOINT ("$RIGID/global/seed${SEED}/best.pt" "$RIGID/linear_contact/seed${SEED}/best.pt" "$RIGID/angular_contact/seed${SEED}/best.pt")
  if (! -f "$CHECKPOINT") then
    echo "ERROR: missing frozen selected-rigid checkpoint: $CHECKPOINT"
    exit 1
  endif
end
if (! -f "$MANIFEST" || ! -f "$CONFIG") then
  echo "ERROR: run this launcher from the dino-mechanics-memory project root"
  exit 1
endif

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$RUN/banks" "$RUN/interaction/seed${SEED}" "$RUN/single_0/seed${SEED}" "$RUN/multi_mean/seed${SEED}" "$RUN/deployed"
set TIMING = "$RUN/stage_timings.tsv"
if (! -e "$TIMING") echo "seed arm stage elapsed_seconds" >! "$TIMING"

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

foreach ARM (single_0 multi_mean)
  set BANK = "$RUN/banks/${ARM}.pt"
  if (! -e "$BANK") then
    set START = `date +%s`
    $PYTHON -m dino_mechanics_memory.cli build-bank --dataset "$DATASET" --manifest "$MANIFEST" --output "$BANK" --seed "$SEED" --variant "$ARM"
    if ($status != 0) exit 1
    set END = `date +%s`; @ ELAPSED = $END - $START
    echo "$SEED $ARM build_bank $ELAPSED" >> "$TIMING"
  else
    echo "$ARM bank already present; retaining immutable input"
  endif
end

set INTERACTION = "$RUN/interaction/seed${SEED}"
if (! -e "$INTERACTION/complete.json") then
  if (-e "$INTERACTION/best.pt" && ! -e "$INTERACTION/latest.pt") then
    echo "ERROR: interaction checkpoint cannot be safely resumed"
    exit 1
  endif
  set START = `date +%s`
  $PYTHON -m dino_mechanics_memory.cli train shared-interaction --dataset "$DATASET" --manifest "$MANIFEST" --output "$INTERACTION" --seed "$SEED" --config "$CONFIG" --device cuda --epochs 60 --draws 40 --lr 0.0003 --patience 12 --accumulation 4 --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 --global-checkpoint "$RIGID/global/seed${SEED}/best.pt" --linear-checkpoint "$RIGID/linear_contact/seed${SEED}/best.pt" --angular-checkpoint "$RIGID/angular_contact/seed${SEED}/best.pt"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "$SEED shared interaction $ELAPSED" >> "$TIMING"
endif

foreach ARM (single_0 multi_mean)
  set OUTPUT = "$RUN/${ARM}/seed${SEED}"
  set BANK = "$RUN/banks/${ARM}.pt"
  if (! -e "$OUTPUT/complete.json") then
    if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
      echo "ERROR: $ARM checkpoint cannot be safely resumed"
      exit 1
    endif
    set START = `date +%s`
    $PYTHON -m dino_mechanics_memory.cli train shared-memory-first --dataset "$DATASET" --manifest "$MANIFEST" --output "$OUTPUT" --seed "$SEED" --config "$CONFIG" --device cuda --epochs 80 --draws 40 --lr 0.0003 --patience 15 --accumulation 4 --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 --global-checkpoint "$RIGID/global/seed${SEED}/best.pt" --linear-checkpoint "$RIGID/linear_contact/seed${SEED}/best.pt" --angular-checkpoint "$RIGID/angular_contact/seed${SEED}/best.pt" --interaction-checkpoint "$INTERACTION/best.pt" --bank "$BANK"
    if ($status != 0) exit 1
    set END = `date +%s`; @ ELAPSED = $END - $START
    echo "$SEED $ARM memory_first $ELAPSED" >> "$TIMING"
  endif
  if (! -e "$RUN/deployed/${ARM}_tokens.pt") then
    $PYTHON -m dino_mechanics_memory.cli export-deployed-tokens --bank "$BANK" --checkpoint "$OUTPUT/best.pt" --output "$RUN/deployed/${ARM}_tokens.pt" --config "$CONFIG"
    if ($status != 0) exit 1
  endif
end

echo "Single-0 vs Multi-mean experiment complete: $RUN"
