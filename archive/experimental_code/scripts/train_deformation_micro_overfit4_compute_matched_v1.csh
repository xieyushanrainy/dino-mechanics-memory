#!/bin/csh -f

# Resumable compute-matched four-object diagnostic.  Sixty-four balanced draws
# give every UID 16 samples/epoch, matching each single-object arm's exposure.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_deformation_micro_overfit4_compute_matched_v1.csh [absolute/path/to/new_datasets]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv == 1) set DATASET = "$1"
set MANIFEST = data/manifests/deformation_pure_cohorts_v1_candidate.json
set UID_FILE = data/manifests/deformation_micro_overfit4_v1_uids.json
set CONFIG = config/deformation_micro_overfit4_v1.json
set RIGID = runs/official_rigid_multiboundary_v2
set INTERACTION = runs/deformation_single0_multimean_v1/interaction/seed42/best.pt
set RUN = runs/deformation_micro_overfit4_compute_matched_v1
set BANK = "$RUN/banks/self4_single_0.pt"
set OUTPUT = "$RUN/self_retrieval/seed42"
set SEED = 42
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach ROOT (realistic_1k v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end
foreach INPUT ("$MANIFEST" "$UID_FILE" "$CONFIG" "$INTERACTION" "$RIGID/global/seed${SEED}/best.pt" "$RIGID/linear_contact/seed${SEED}/best.pt" "$RIGID/angular_contact/seed${SEED}/best.pt")
  if (! -f "$INPUT") then
    echo "ERROR: required frozen input missing: $INPUT"
    exit 1
  endif
end

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$RUN/banks" "$OUTPUT"
set TIMING = "$RUN/stage_timings.tsv"
if (! -e "$TIMING") echo "seed arm stage launcher_segment_seconds" >! "$TIMING"

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

if (! -e "$BANK") then
  set START = `date +%s`
  $PYTHON -m dino_mechanics_memory.cli build-bank \
    --dataset "$DATASET" --manifest "$MANIFEST" --output "$BANK" \
    --seed "$SEED" --variant single_0 --soft-only --uids-json "$UID_FILE"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "$SEED self4_compute_matched build_bank $ELAPSED" >> "$TIMING"
endif

if (! -e "$OUTPUT/complete.json") then
  if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
    echo "ERROR: compute-matched checkpoint has best.pt but no latest.pt; refusing unsafe resume"
    exit 1
  endif
  set START = `date +%s`
  $PYTHON -m dino_mechanics_memory.cli train shared-memory-first \
    --dataset "$DATASET" --manifest "$MANIFEST" --output "$OUTPUT" \
    --seed "$SEED" --config "$CONFIG" --device cuda \
    --epochs 150 --draws 64 --lr 0.0003 --patience 30 --accumulation 4 \
    --lr-plateau-patience 6 --lr-plateau-factor 0.5 --min-lr 0.000001 \
    --micro-overfit-uid-file "$UID_FILE" \
    --global-checkpoint "$RIGID/global/seed${SEED}/best.pt" \
    --linear-checkpoint "$RIGID/linear_contact/seed${SEED}/best.pt" \
    --angular-checkpoint "$RIGID/angular_contact/seed${SEED}/best.pt" \
    --interaction-checkpoint "$INTERACTION" --bank "$BANK"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "$SEED self4_compute_matched memory_first $ELAPSED" >> "$TIMING"
endif

$PYTHON scripts/summarize_deformation_micro_overfit4_compute_matched_v1.py \
  --run "$OUTPUT" --uids "$UID_FILE" --output "$RUN/summary.json"
if ($status != 0) exit 1
echo "Compute-matched four-object experiment complete: $RUN/summary.json"
