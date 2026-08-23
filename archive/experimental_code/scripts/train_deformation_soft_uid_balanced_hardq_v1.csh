#!/bin/csh -f

# Full pure-soft Single-0 training with UID-uniform exposure, a 20% hard-
# quartile mixture, per-UID monitoring, and three retrieval evaluation panels.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_deformation_soft_uid_balanced_hardq_v1.csh [absolute/path/to/new_datasets]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv == 1) set DATASET = "$1"
set MANIFEST = data/manifests/deformation_pure_cohorts_v1_candidate.json
set CONFIG = config/deformation_single0_oracle_gate_v1.json
set RIGID = runs/official_rigid_multiboundary_v2
set SOURCE = runs/deformation_single0_multimean_v1
set INTERACTION = "$SOURCE/interaction/seed42/best.pt"
set PRIOR = runs/deformation_single0_oracle_gate_v1
set RUN = runs/deformation_soft_uid_balanced_hardq_v1
set BANK = "$RUN/banks/soft_only_single_0.pt"
set OUTPUT = "$RUN/train/seed42"
set HARD_UIDS = "$RUN/hard_quartile_uids.json"
set SEED = 42
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach ROOT (realistic_1k v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end
foreach INPUT ("$MANIFEST" "$CONFIG" "$INTERACTION" "$PRIOR/oracle_gate/seed42/best.pt" "$PRIOR/banks/soft_only_single_0.pt" "$RIGID/global/seed${SEED}/best.pt" "$RIGID/linear_contact/seed${SEED}/best.pt" "$RIGID/angular_contact/seed${SEED}/best.pt")
  if (! -f "$INPUT") then
    echo "ERROR: required frozen input missing: $INPUT"
    exit 1
  endif
end

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$RUN/banks" "$OUTPUT" "$RUN/deployed"
set TIMING = "$RUN/stage_timings.tsv"
if (! -e "$TIMING") echo "seed arm stage launcher_segment_seconds" >! "$TIMING"

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

if (! -e "$BANK") then
  set START = `date +%s`
  $PYTHON -m dino_mechanics_memory.cli build-bank \
    --dataset "$DATASET" --manifest "$MANIFEST" --output "$BANK" \
    --seed "$SEED" --variant single_0 --soft-only
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "$SEED hardq build_soft_bank $ELAPSED" >> "$TIMING"
endif

if (! -e "$HARD_UIDS") then
  set START = `date +%s`
  $PYTHON scripts/evaluate_deformation_retrieval_panels_v1.py \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --checkpoint "$PRIOR/oracle_gate/seed42/best.pt" \
    --bank "$PRIOR/banks/soft_only_single_0.pt" --rigid-run "$RIGID" \
    --panels train_leave_one_out --output "$RUN/prior_train_leave_one_out.json" \
    --hard-uids-output "$HARD_UIDS" --seed "$SEED"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "$SEED hardq select_training_hard_quartile $ELAPSED" >> "$TIMING"
endif

if (! -e "$OUTPUT/complete.json") then
  if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
    echo "ERROR: hard-quartile run has best.pt but no latest.pt; refusing unsafe resume"
    exit 1
  endif
  set START = `date +%s`
  $PYTHON -m dino_mechanics_memory.cli train shared-memory-first \
    --dataset "$DATASET" --manifest "$MANIFEST" --output "$OUTPUT" \
    --seed "$SEED" --config "$CONFIG" --device cuda \
    --epochs 40 --draws 320 --lr 0.0003 --patience 10 --accumulation 4 \
    --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 \
    --soft-only-deformation --hard-uid-file "$HARD_UIDS" --hard-uid-fraction 0.2 \
    --global-checkpoint "$RIGID/global/seed${SEED}/best.pt" \
    --linear-checkpoint "$RIGID/linear_contact/seed${SEED}/best.pt" \
    --angular-checkpoint "$RIGID/angular_contact/seed${SEED}/best.pt" \
    --interaction-checkpoint "$INTERACTION" --bank "$BANK"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "$SEED hardq memory_first $ELAPSED" >> "$TIMING"
endif

if (! -e "$RUN/retrieval_panels.json") then
  set START = `date +%s`
  $PYTHON scripts/evaluate_deformation_retrieval_panels_v1.py \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --checkpoint "$OUTPUT/best.pt" --bank "$BANK" --rigid-run "$RIGID" \
    --output "$RUN/retrieval_panels.json" --seed "$SEED"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "$SEED hardq evaluate_retrieval_panels $ELAPSED" >> "$TIMING"
endif

if (! -e "$RUN/deployed/hardq_tokens.pt") then
  $PYTHON -m dino_mechanics_memory.cli export-deployed-tokens \
    --bank "$BANK" --checkpoint "$OUTPUT/best.pt" \
    --output "$RUN/deployed/hardq_tokens.pt" --config "$CONFIG"
  if ($status != 0) exit 1
endif

$PYTHON scripts/summarize_deformation_soft_uid_balanced_hardq_v1.py \
  --run "$RUN" --output "$RUN/summary.json"
if ($status != 0) exit 1
echo "Soft UID-balanced hard-quartile experiment complete: $RUN/summary.json"
