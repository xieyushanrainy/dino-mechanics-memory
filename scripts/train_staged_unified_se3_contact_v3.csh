#!/bin/csh -f

# Three resumable optimization stages, one deployable unified v3 module.
if ($#argv > 2) then
  echo "Usage: csh -f scripts/train_staged_unified_se3_contact_v3.csh [dataset_root] [42|123|all]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set REQUESTED = 42
if ($#argv >= 1) set DATASET = "$1"
if ($#argv == 2) set REQUESTED = "$2"
if ("$REQUESTED" != "all" && "$REQUESTED" != "42" && "$REQUESTED" != "123") then
  echo "ERROR: seed must be 42, 123, or all"
  exit 2
endif
set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set CONFIG = config/rigid_multiboundary_v2.json
set GLOBAL_RUN = runs/official_rigid_multiboundary_v2/global
set RUN = runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged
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
mkdir -p "$RUN"
set TIMING = "$RUN/stage_timings.tsv"
if (! -e "$TIMING") echo "seed stage elapsed_seconds" >! "$TIMING"
set SEEDS = (42 123)
if ("$REQUESTED" != "all") set SEEDS = ($REQUESTED)
$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1
foreach SEED ($SEEDS)
  set GLOBAL = "$GLOBAL_RUN/seed${SEED}/best.pt"
  set LINEAR = "$RUN/linear/seed${SEED}"
  set ANGULAR = "$RUN/angular/seed${SEED}"
  set JOINT = "$RUN/joint/seed${SEED}"
  if (! -e "$GLOBAL") then
    echo "ERROR: frozen global seed ${SEED} checkpoint missing: $GLOBAL"
    exit 1
  endif
  foreach STAGE_DIR ($LINEAR $ANGULAR $JOINT)
    mkdir -p "$STAGE_DIR"
    if (-e "$STAGE_DIR/best.pt" && ! -e "$STAGE_DIR/latest.pt") then
      echo "ERROR: $STAGE_DIR has best.pt but no latest.pt; refusing unsafe resume"
      exit 1
    endif
  end
  if (! -e "$LINEAR/complete.json") then
    set START = `date +%s`
    $PYTHON scripts/train_staged_unified_se3_contact.py \
      --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
      --global-checkpoint "$GLOBAL" --output "$LINEAR" --stage linear \
      --seed "$SEED" --device cuda --epochs 150 --draws 120 \
      --lr 0.0003 --patience 20
    if ($status != 0) exit 1
    set END = `date +%s`; @ ELAPSED = $END - $START
    echo "$SEED linear $ELAPSED" >> "$TIMING"
  endif
  $PYTHON scripts/evaluate_unified_se3_contact_corrector.py \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$GLOBAL" --corrector-checkpoint "$LINEAR/best.pt" \
    --architecture v3 --checkpoint-stage linear \
    --output "$LINEAR/validation_metrics.json" --device cuda
  if ($status != 0) exit 1
  if (! -e "$ANGULAR/complete.json") then
    set START = `date +%s`
    $PYTHON scripts/train_staged_unified_se3_contact.py \
      --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
      --global-checkpoint "$GLOBAL" --initialize-from "$LINEAR/best.pt" \
      --output "$ANGULAR" --stage angular --seed "$SEED" --device cuda \
      --epochs 150 --draws 120 --lr 0.00005 --patience 20
    if ($status != 0) exit 1
    set END = `date +%s`; @ ELAPSED = $END - $START
    echo "$SEED angular $ELAPSED" >> "$TIMING"
  endif
  $PYTHON scripts/evaluate_unified_se3_contact_corrector.py \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$GLOBAL" --corrector-checkpoint "$ANGULAR/best.pt" \
    --architecture v3 --checkpoint-stage angular \
    --output "$ANGULAR/validation_metrics.json" --device cuda
  if ($status != 0) exit 1
  if (! -e "$JOINT/complete.json") then
    set START = `date +%s`
    $PYTHON scripts/train_staged_unified_se3_contact.py \
      --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
      --global-checkpoint "$GLOBAL" --initialize-from "$ANGULAR/best.pt" \
      --output "$JOINT" --stage joint --seed "$SEED" --device cuda \
      --epochs 30 --draws 120 --lr 0.00001 --patience 8
    if ($status != 0) exit 1
    set END = `date +%s`; @ ELAPSED = $END - $START
    echo "$SEED joint $ELAPSED" >> "$TIMING"
  endif
  $PYTHON scripts/evaluate_unified_se3_contact_corrector.py \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$GLOBAL" --corrector-checkpoint "$JOINT/best.pt" \
    --architecture v3 --checkpoint-stage joint \
    --output "$JOINT/validation_metrics.json" --device cuda
  if ($status != 0) exit 1
end
echo "Staged unified SE(3) v3 complete: $RUN"
