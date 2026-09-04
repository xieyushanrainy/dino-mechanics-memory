#!/bin/csh -f

# Unattended sweep over the angular contact expert, for the resting-pose
# ("impossible balance") problem. One command, no babysitting, one comparison
# table at the end.
#
# WHAT IS BEING TESTED
# E7 tried a stability objective and made the target metric worse
# (unstable_rest_fraction 0.4667 -> 0.4791). Two bugs in the objective were
# found and fixed (unbounded squared hinge that took 85% of the gradient; a mean
# where the metric counts a threshold). A third claim -- that the layer is gated
# off at rest -- was MEASURED AND FOUND FALSE: contact strength is 0.645 at rest
# vs 0.683 at impact.
#
# So the corrected objective has never actually been tested. This sweep tests it
# across the two axes most likely to matter, rather than one at a time.
#
# THE AXES
#   stability weight  how hard to push on stability vs everything else.
#                     At weight 1.0 the bounded term is ~10% of the objective.
#   learning rate     E7's angular correction grew 6.5% in 92 epochs with an
#                     OPEN gate and 85% of the gradient. That is the single most
#                     suspicious number in the whole experiment, and a head that
#                     simply learns too slowly is the cheapest explanation.
#   temperature       one arm sharpens the soft count toward the true threshold.
#
# WHAT TO LOOK FOR IN THE SUMMARY
#   unstable_rest_fraction falling from 0.4661 is the goal.
#   false_floating_rate must not exceed 0.0336 -- that is the failure mode that
#     killed the historical angular corrector (3.97% -> 15.39%).
#   correction_size is the diagnostic: if it stays ~0.02 across EVERY arm, the
#     head is not moving no matter how it is pushed, which points at an
#     optimisation barrier (escaping a balanced pose needs a large rotation
#     through intermediate poses that score worse) rather than at tuning. That
#     result would justify switching to refinement/projection.
#
# Runs sequentially: one GPU, and concurrent training jobs already caused an OOM
# once in this project. Completed arms are skipped, so rerunning resumes.

if ($#argv > 3) then
  echo "Usage: csh -f experiments/angular_contact_expert_v1/lab/run_angular_sweep.csh [dataset_root] [epochs] [run_name]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set EPOCHS = 60
set RUNNAME = angular_sweep_v1
set SEED = 42

if ($#argv >= 1) then
  set DATASET = "$argv[1]"
endif
if ($#argv >= 2) then
  set EPOCHS = "$argv[2]"
endif
if ($#argv >= 3) then
  set RUNNAME = "$argv[3]"
endif

# name : stability_weight : learning_rate : temperature
set CONFIGS = ( \
  "w1_lr1e4_t10:1.0:1e-4:0.10" \
  "w1_lr5e4_t10:1.0:5e-4:0.10" \
  "w3_lr1e4_t10:3.0:1e-4:0.10" \
  "w3_lr5e4_t10:3.0:5e-4:0.10" \
  "w1_lr5e4_t05:1.0:5e-4:0.05" \
  "w0_lr5e4_t10:0.0:5e-4:0.10" \
)

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set GLOBAL = "$REPO/runs/official_rigid_multiboundary_v2/global/seed42/best.pt"
set LINEAR = "$REPO/runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt"
set MIGRATED = "$REPO/runs/migrated_v4_stack/global_seed42_migrated.pt"
set OUTROOT = "$REPO/runs/$RUNNAME"

set DEVICE = cuda
if ($?DMM_DEVICE) then
  set DEVICE = "$DMM_DEVICE"
endif

mkdir -p "$OUTROOT"
echo "angular sweep starting `date`" >>! "$OUTROOT/console.log"
echo "  output=runs/$RUNNAME  epochs=$EPOCHS  device=$DEVICE  arms=$#CONFIGS" \
  |& tee -a "$OUTROOT/console.log"

if (! -d "$DATASET") then
  echo "dataset root not found: $DATASET" |& tee -a "$OUTROOT/console.log"
  exit 1
endif
foreach REQUIRED ("$MANIFEST" "$CONFIG" "$GLOBAL" "$LINEAR")
  if (! -f "$REQUIRED") then
    echo "required file not found: $REQUIRED" |& tee -a "$OUTROOT/console.log"
    exit 1
  endif
end

set PY = python
if (-x "$REPO/.venv/bin/python") set PY = "$REPO/.venv/bin/python"

setenv PYTHONPATH "$REPO/src"
setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True

if (! -f "$MIGRATED") then
  echo "migrating the frozen global trunk (commit 2633b68 narrowed the encoder)" \
    |& tee -a "$OUTROOT/console.log"
  mkdir -p "$REPO/runs/migrated_v4_stack"
  $PY "$REPO/experiments/rotation_rigid_prior_twopass_v1/probes/migrate_input_mask_checkpoint.py" \
    --checkpoint "$GLOBAL" --output "$MIGRATED" |& tee -a "$OUTROOT/console.log"
  if ($status != 0) then
    echo "migration failed; refusing to run" |& tee -a "$OUTROOT/console.log"
    exit 1
  endif
endif

echo "auditing frozen dataset contract" |& tee -a "$OUTROOT/console.log"
$PY -m dino_mechanics_memory.cli audit "$MANIFEST" |& tee -a "$OUTROOT/console.log"
if ($status != 0) then
  echo "dataset audit failed; refusing to run" |& tee -a "$OUTROOT/console.log"
  exit 1
endif

foreach ENTRY ($CONFIGS)
  set NAME = `echo "$ENTRY" | cut -d: -f1`
  set WEIGHT = `echo "$ENTRY" | cut -d: -f2`
  set LR = `echo "$ENTRY" | cut -d: -f3`
  set TEMP = `echo "$ENTRY" | cut -d: -f4`
  set OUT = "$OUTROOT/$NAME"

  if (-f "$OUT/complete.json") then
    echo "=== $NAME already complete, skipping ===" |& tee -a "$OUTROOT/console.log"
    continue
  endif
  if (-f "$OUT/best.pt" && ! -f "$OUT/latest.pt") then
    echo "$OUT holds best.pt without latest.pt; refusing an unsafe resume" \
      |& tee -a "$OUTROOT/console.log"
    continue
  endif
  mkdir -p "$OUT"

  echo "=== $NAME (weight=$WEIGHT lr=$LR temp=$TEMP) start `date` ===" \
    |& tee -a "$OUTROOT/console.log"
  $PY -m experiments.angular_contact_expert_v1.train \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$MIGRATED" --linear-checkpoint "$LINEAR" \
    --output "$OUT" --seed $SEED --device "$DEVICE" \
    --epochs $EPOCHS --draws 120 --lr $LR --patience 20 \
    --stability-weight $WEIGHT --stability-temperature $TEMP \
    |& tee -a "$OUT/train.log" "$OUTROOT/console.log"

  if (-f "$OUT/best.pt") then
    echo "--- evaluating $NAME ---" |& tee -a "$OUTROOT/console.log"
    $PY -m experiments.angular_contact_expert_v1.evaluate \
      --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
      --global-checkpoint "$MIGRATED" --linear-checkpoint "$LINEAR" \
      --angular-checkpoint "$OUT/best.pt" \
      --output "$OUTROOT/evaluation_$NAME.json" --device "$DEVICE" \
      |& tee -a "$OUTROOT/console.log"
  else
    echo "--- $NAME produced no checkpoint; skipping evaluation ---" \
      |& tee -a "$OUTROOT/console.log"
  endif
  echo "=== $NAME done `date` ===" |& tee -a "$OUTROOT/console.log"
end

echo |& tee -a "$OUTROOT/console.log"
echo "=== SWEEP SUMMARY ===" |& tee -a "$OUTROOT/console.log"
$PY "$REPO/experiments/angular_contact_expert_v1/lab/summarise_angular_sweep.py" \
  --run "$OUTROOT" |& tee -a "$OUTROOT/console.log"

set BUNDLE = "$REPO/runs/${RUNNAME}_results.tgz"
tar czf "$BUNDLE" --exclude='*.pt' -C "$REPO/runs" "$RUNNAME"
echo
echo "=========================================================="
echo "download this for analysis:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo "=========================================================="
