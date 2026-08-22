#!/bin/csh -f

# Immediate visible-deformation experiment: exact-zero rigid oracle branch;
# soft branch uses vector + amplitude + direction losses.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_deformation_oracle_anticollapse_v1.csh [absolute/path/to/new_datasets]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv == 1) set DATASET = "$1"
set MANIFEST = data/manifests/deformation_pure_cohorts_v1_candidate.json
set CONFIG = config/deformation_single0_oracle_gate_v1.json
set RIGID = runs/official_rigid_multiboundary_v2
set SOURCE = runs/deformation_single0_multimean_v1
set INTERACTION = "$SOURCE/interaction/seed42/best.pt"
set BASELINE = runs/deformation_single0_oracle_gate_v1
set BANK = "$BASELINE/banks/soft_only_single_0.pt"
set RUN = runs/deformation_oracle_anticollapse_v1
set OUTPUT = "$RUN/oracle_anticollapse/seed42"
set SEED = 42
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach ROOT (realistic_1k v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end
foreach INPUT ("$MANIFEST" "$CONFIG" "$INTERACTION" "$BANK" "$BASELINE/comparison.json" "$RIGID/global/seed${SEED}/best.pt" "$RIGID/linear_contact/seed${SEED}/best.pt" "$RIGID/angular_contact/seed${SEED}/best.pt")
  if (! -f "$INPUT") then
    echo "ERROR: required frozen input missing: $INPUT"
    exit 1
  endif
end

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$OUTPUT" "$RUN/deployed"
set TIMING = "$RUN/stage_timings.tsv"
if (! -e "$TIMING") echo "seed arm stage launcher_segment_seconds" >! "$TIMING"

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

if (! -e "$OUTPUT/complete.json") then
  if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
    echo "ERROR: anti-collapse run has best.pt but no latest.pt; refusing unsafe resume"
    exit 1
  endif
  set START = `date +%s`
  $PYTHON -m dino_mechanics_memory.cli train shared-memory-first \
    --dataset "$DATASET" --manifest "$MANIFEST" --output "$OUTPUT" \
    --seed "$SEED" --config "$CONFIG" --device cuda \
    --epochs 40 --draws 320 --lr 0.0003 --patience 10 --accumulation 4 \
    --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 \
    --oracle-deformation-gate \
    --soft-amplitude-weight 0.5 --soft-direction-weight 0.1 \
    --global-checkpoint "$RIGID/global/seed${SEED}/best.pt" \
    --linear-checkpoint "$RIGID/linear_contact/seed${SEED}/best.pt" \
    --angular-checkpoint "$RIGID/angular_contact/seed${SEED}/best.pt" \
    --interaction-checkpoint "$INTERACTION" --bank "$BANK"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "$SEED oracle_anticollapse memory_first $ELAPSED" >> "$TIMING"
endif

if (! -e "$RUN/retrieval_panels.json") then
  set START = `date +%s`
  $PYTHON scripts/evaluate_deformation_retrieval_panels_v1.py \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --checkpoint "$OUTPUT/best.pt" --bank "$BANK" --rigid-run "$RIGID" \
    --output "$RUN/retrieval_panels.json" --seed "$SEED"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "$SEED oracle_anticollapse evaluate_soft_panels $ELAPSED" >> "$TIMING"
endif

if (! -e "$RUN/deployed/oracle_anticollapse_tokens.pt") then
  $PYTHON -m dino_mechanics_memory.cli export-deployed-tokens \
    --bank "$BANK" --checkpoint "$OUTPUT/best.pt" \
    --output "$RUN/deployed/oracle_anticollapse_tokens.pt" --config "$CONFIG"
  if ($status != 0) exit 1
endif

$PYTHON scripts/summarize_deformation_oracle_anticollapse_v1.py \
  --run "$RUN" --baseline "$BASELINE" --output "$RUN/summary.json"
if ($status != 0) exit 1
echo "Oracle anti-collapse experiment complete: $RUN/summary.json"
