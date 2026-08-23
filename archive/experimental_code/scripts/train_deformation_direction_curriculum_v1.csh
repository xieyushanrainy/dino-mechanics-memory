#!/bin/csh -f

# Two-stage anti-collapse -> vector-refinement curriculum. Stage 1 starts from
# the official frozen rigid path and fresh memory-first deformation decoder.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_deformation_direction_curriculum_v1.csh [absolute/path/to/new_datasets]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv == 1) set DATASET = "$1"
set MANIFEST = data/manifests/deformation_pure_cohorts_v1_candidate.json
set CONFIG = config/deformation_single0_oracle_gate_v1.json
set RIGID = runs/official_rigid_multiboundary_v2
set INTERACTION = runs/deformation_single0_multimean_v1/interaction/seed42/best.pt
set BANK = runs/deformation_single0_oracle_gate_v1/banks/soft_only_single_0.pt
set BASELINE = runs/deformation_oracle_anticollapse_v1
set RUN = runs/deformation_direction_curriculum_v1
set STAGE1 = "$RUN/stage1_direction/seed42"
set STAGE2 = "$RUN/stage2_vector_refine/seed42"
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach ROOT (realistic_1k v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end
foreach INPUT ("$MANIFEST" "$CONFIG" "$INTERACTION" "$BANK" "$BASELINE/summary.json" "$RIGID/global/seed42/best.pt" "$RIGID/linear_contact/seed42/best.pt" "$RIGID/angular_contact/seed42/best.pt")
  if (! -f "$INPUT") then
    echo "ERROR: required frozen input missing: $INPUT"
    exit 1
  endif
end

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$STAGE1" "$STAGE2" "$RUN/deployed"
set TIMING = "$RUN/stage_timings.tsv"
if (! -e "$TIMING") echo "stage launcher_segment_seconds" >! "$TIMING"

# Stage 1 deliberately has no --initial-checkpoint: the deformation decoder is
# freshly initialized while the corrected global/linear/angular path is frozen.
if (! -e "$STAGE1/complete.json") then
  if (-e "$STAGE1/best.pt" && ! -e "$STAGE1/latest.pt") then
    echo "ERROR: stage 1 has best.pt but no latest.pt; refusing unsafe resume"
    exit 1
  endif
  set START = `date +%s`
  $PYTHON -m dino_mechanics_memory.cli train shared-memory-first \
    --dataset "$DATASET" --manifest "$MANIFEST" --output "$STAGE1" \
    --seed 42 --config "$CONFIG" --device cuda \
    --epochs 24 --draws 320 --lr 0.0003 --patience 12 --accumulation 4 \
    --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 \
    --oracle-deformation-gate \
    --soft-amplitude-weight 0.5 --soft-direction-weight 0.5 \
    --checkpoint-min-soft-amplitude-fraction 0.4 \
    --checkpoint-min-soft-direction-cosine 0.35 \
    --global-checkpoint "$RIGID/global/seed42/best.pt" \
    --linear-checkpoint "$RIGID/linear_contact/seed42/best.pt" \
    --angular-checkpoint "$RIGID/angular_contact/seed42/best.pt" \
    --interaction-checkpoint "$INTERACTION" --bank "$BANK"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "stage1_direction $ELAPSED" >> "$TIMING"
endif

if (! -f "$STAGE1/best.pt") then
  echo "ERROR: stage 1 completed without a selectable checkpoint"
  exit 1
endif

# Stage 2 is the only transfer: it imports the selected Stage-1 memory-first
# state, decays the two auxiliaries, and retains a one-sided amplitude floor.
if (! -e "$STAGE2/complete.json") then
  if (-e "$STAGE2/best.pt" && ! -e "$STAGE2/latest.pt") then
    echo "ERROR: stage 2 has best.pt but no latest.pt; refusing unsafe resume"
    exit 1
  endif
  set START = `date +%s`
  $PYTHON -m dino_mechanics_memory.cli train shared-memory-first \
    --dataset "$DATASET" --manifest "$MANIFEST" --output "$STAGE2" \
    --seed 42 --config "$CONFIG" --device cuda \
    --epochs 20 --draws 320 --lr 0.0001 --patience 8 --accumulation 4 \
    --lr-plateau-patience 3 --lr-plateau-factor 0.5 --min-lr 0.000001 \
    --oracle-deformation-gate --initial-checkpoint "$STAGE1/best.pt" \
    --soft-amplitude-weight 0.25 --soft-amplitude-end-weight 0.05 \
    --soft-direction-weight 0.25 --soft-direction-end-weight 0.05 \
    --soft-amplitude-floor 0.4 --soft-amplitude-floor-weight 1.0 \
    --checkpoint-min-soft-amplitude-fraction 0.4 \
    --checkpoint-min-soft-direction-cosine 0.35 \
    --global-checkpoint "$RIGID/global/seed42/best.pt" \
    --linear-checkpoint "$RIGID/linear_contact/seed42/best.pt" \
    --angular-checkpoint "$RIGID/angular_contact/seed42/best.pt" \
    --interaction-checkpoint "$INTERACTION" --bank "$BANK"
  if ($status != 0) exit 1
  set END = `date +%s`; @ ELAPSED = $END - $START
  echo "stage2_vector_refine $ELAPSED" >> "$TIMING"
endif

if (! -e "$RUN/retrieval_panels.json") then
  $PYTHON scripts/evaluate_deformation_retrieval_panels_v1.py \
    --dataset "$DATASET" --manifest "$MANIFEST" \
    --checkpoint "$STAGE2/best.pt" --bank "$BANK" --rigid-run "$RIGID" \
    --output "$RUN/retrieval_panels.json" --seed 42
  if ($status != 0) exit 1
endif

if (! -e "$RUN/deployed/direction_curriculum_tokens.pt") then
  $PYTHON -m dino_mechanics_memory.cli export-deployed-tokens \
    --bank "$BANK" --checkpoint "$STAGE2/best.pt" \
    --output "$RUN/deployed/direction_curriculum_tokens.pt" --config "$CONFIG"
  if ($status != 0) exit 1
endif

$PYTHON scripts/summarize_deformation_direction_curriculum_v1.py \
  --run "$RUN" --baseline "$BASELINE" --output "$RUN/summary.json"
if ($status != 0) exit 1
echo "Direction curriculum complete: $RUN/summary.json"
