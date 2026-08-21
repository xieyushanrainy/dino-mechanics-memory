#!/bin/csh -f

# Sequential, resumable two-seed launcher. The frozen global model is reused;
# the unified stage replaces both legacy contact correctors.
if ($#argv > 2) then
  echo "Usage: csh -f scripts/train_unified_se3_contact.csh [dataset_root] [42|123|all]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set REQUESTED = all
if ($#argv >= 1) set DATASET = "$1"
if ($#argv == 2) set REQUESTED = "$2"
if ("$REQUESTED" != "all" && "$REQUESTED" != "42" && "$REQUESTED" != "123") then
  echo "ERROR: seed must be 42, 123, or all"
  exit 2
endif

set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set CONFIG = config/rigid_multiboundary_v2.json
set GLOBAL_RUN = runs/official_rigid_multiboundary_v2/global
set RUN = runs/official_rigid_multiboundary_v2_unified_se3_contact_v1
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
mkdir -p "$RUN/unified_contact"
set TIMING = "$RUN/stage_timings.tsv"
if (! -e "$TIMING") echo "seed stage elapsed_seconds" >! "$TIMING"
set SEEDS = (42 123)
if ("$REQUESTED" != "all") set SEEDS = ($REQUESTED)

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

foreach SEED ($SEEDS)
  set GLOBAL = "$GLOBAL_RUN/seed${SEED}/best.pt"
  set OUTPUT = "$RUN/unified_contact/seed${SEED}"
  if (! -e "$GLOBAL") then
    echo "ERROR: frozen global seed ${SEED} checkpoint missing: $GLOBAL"
    exit 1
  endif
  mkdir -p "$OUTPUT"
  if (! -e "$OUTPUT/complete.json") then
    if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
      echo "ERROR: unified seed ${SEED} has best.pt but no latest.pt; refusing unsafe resume"
      exit 1
    endif
    set START = `date +%s`
    $PYTHON scripts/train_unified_se3_contact_corrector.py \
      --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
      --global-checkpoint "$GLOBAL" --output "$OUTPUT" --seed "$SEED" \
      --device cuda --epochs 220 --draws 120 --lr 0.00005 --patience 30
    if ($status != 0) exit 1
    set END = `date +%s`; @ ELAPSED = $END - $START
    echo "$SEED unified_contact $ELAPSED" >> "$TIMING"
  else
    echo "seed ${SEED} unified contact already complete; retaining checkpoint"
  endif

  $PYTHON scripts/evaluate_unified_se3_contact_corrector.py \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$GLOBAL" --corrector-checkpoint "$OUTPUT/best.pt" \
    --output "$OUTPUT/validation_metrics.json" --device cuda
  if ($status != 0) exit 1
end

echo "Unified SE(3) contact run complete: $RUN"
