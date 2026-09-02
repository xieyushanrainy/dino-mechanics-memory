#!/bin/csh -f

# E13: train the FULL rigid training set to 160 passes per episode, and watch
# whether fitting better improves generalisation.
#
# WHY
# E12 (matched passes) showed fit error is flat in dataset size once every
# episode gets equal training:
#
#     N= 20  14.5 deg      N=100  13.3 deg
#     N= 50  10.2 deg      N=200  14.8 deg
#
# and that fit error is governed almost entirely by PASSES PER EPISODE:
#
#     16 passes -> 47.9 deg   (what the real 209-epoch run gave each episode)
#    160 passes -> ~10-15 deg
#    400 passes -> 1.9 deg
#   8000 passes -> 0.11 deg
#
# So the deployed model's 47.9 deg training error is what ~16 passes predicts.
# It is not capacity (4x parameters made fitting worse), not representation (it
# memorises 20 episodes), and not dataset size (flat above). It is undertraining.
#
# THE QUESTION THIS RUN ANSWERS
# Whether that matters. In E12 validation sat at 49-57 deg for every subset,
# while the fully trained 209-epoch model reaches 44.6 -- so fitting the
# training data better did NOT help generalisation at those scales. This run
# takes the full 1584 rigid episodes to 160 passes and logs fit AND validation
# at every checkpoint, so the two curves can be read against each other.
#
#   validation falls as fit falls -> undertraining was the real limit, and a
#       longer schedule is the fix. Cheap, and it would reopen the trunk.
#   validation flat or rising while fit falls -> pure memorisation. Longer
#       training is wasted and the answer is inductive bias or the rigid/soft
#       split (E1: soft rotation is only 3.7% better than predicting nothing,
#       yet supplies half the real objective).
#
# COST: 1584 x 160 = 253,440 steps at ~0.29 s/step = ~20 hours.
#
# INTERRUPTIBLE. Resumable training state is written at every checkpoint. A
# SIGINT or SIGTERM is caught, the state is saved, and the process stops
# cleanly; rerunning the SAME command continues from that step. Nothing is lost
# to a killed job, a logout, or a reboot.
#
# ANALYSE IT PARTWAY. The progress file is rewritten at every checkpoint:
#     runs/<run_name>/e13_full_dataset_progress.json
# It holds the whole fit/validation curve so far and is safe to copy while the
# run continues. Periodic model snapshots land in runs/<run_name>/checkpoints/.

if ($#argv > 5) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/run_full_dataset_long.csh [dataset_root] [passes] [check_every] [checkpoint_every] [run_name]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set PASSES = 160
set CHECKEVERY = 4000
set CKPTEVERY = 25000
set RUNNAME = full_dataset_long_v1
set SEED = 42

if ($#argv >= 1) then
  set DATASET = "$argv[1]"
endif
if ($#argv >= 2) then
  set PASSES = "$argv[2]"
endif
if ($#argv >= 3) then
  set CHECKEVERY = "$argv[3]"
endif
if ($#argv >= 4) then
  set CKPTEVERY = "$argv[4]"
endif
if ($#argv >= 5) then
  set RUNNAME = "$argv[5]"
endif

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set OUTROOT = "$REPO/runs/$RUNNAME"
set OUT = "$OUTROOT/e13_full_dataset.json"

set DEVICE = cuda
if ($?DMM_DEVICE) then
  set DEVICE = "$DMM_DEVICE"
endif

if (! -d "$DATASET") then
  echo "dataset root not found: $DATASET"
  exit 1
endif
foreach REQUIRED ("$MANIFEST" "$CONFIG")
  if (! -f "$REQUIRED") then
    echo "required file not found: $REQUIRED"
    exit 1
  endif
end

set PY = python
if (-x "$REPO/.venv/bin/python") set PY = "$REPO/.venv/bin/python"

setenv PYTHONPATH "$REPO/src"
setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True

mkdir -p "$OUTROOT"
# Deliberately NOT refusing when the output exists: rerunning this command is
# how an interrupted run is resumed.
if (-f "$OUT") then
  echo "$OUT already exists - this cell already finished."
  echo "Remove it, or use a different run_name, to train again."
  exit 1
endif

echo "full-dataset long run starting `date`" >>! "$OUTROOT/console.log"
echo "  output=runs/$RUNNAME  passes/episode=$PASSES  device=$DEVICE" \
  |& tee -a "$OUTROOT/console.log"
if (-f "$OUTROOT/checkpoints/resume_w128_N1584.pt") then
  echo "  found resume state - continuing an interrupted run" \
    |& tee -a "$OUTROOT/console.log"
endif

echo "auditing frozen dataset contract" |& tee -a "$OUTROOT/console.log"
$PY -m dino_mechanics_memory.cli audit "$MANIFEST" |& tee -a "$OUTROOT/console.log"
if ($status != 0) then
  echo "dataset audit failed; refusing to run" |& tee -a "$OUTROOT/console.log"
  exit 1
endif

echo "=== full-dataset run start `date` ===" |& tee -a "$OUTROOT/console.log"
$PY -m experiments.rotation_rigid_prior_twopass_v1.probes.e11_capacity_scaling \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --output "$OUT" --device "$DEVICE" --seed $SEED \
  --sizes 100000 --widths 128 \
  --passes-per-episode $PASSES --max-steps 400000 \
  --check-every $CHECKEVERY --checkpoint-every $CKPTEVERY \
  --curve-episodes 128 --validation-episodes 64 \
  --converge-patience 0 --lr-patience 3 --min-lr 3e-5 \
  --resume auto |& tee -a "$OUTROOT/console.log"
echo "=== full-dataset run done `date` ===" |& tee -a "$OUTROOT/console.log"

set BUNDLE = "$REPO/runs/${RUNNAME}_results.tgz"
tar czf "$BUNDLE" --exclude='*.pt' -C "$REPO/runs" "$RUNNAME"
echo
echo "=========================================================="
echo "download this for analysis:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo
echo "to analyse PARTWAY through a running job, copy just:"
echo "  runs/$RUNNAME/e13_full_dataset_progress.json"
echo "=========================================================="
