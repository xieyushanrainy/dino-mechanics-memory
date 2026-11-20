#!/bin/csh -f

# T8 / E32: can a heading-aware objective change what the TRUNK represents?
# Lab (CUDA) version. The MPS attempt is in runs/t8_v1 and did not complete --
# see WHY THIS EXISTS.
#
# WHY T8 IS THE LAST OPEN LEAD
# Every earlier attempt on rotation error changed the HEAD on a fixed trunk
# (E4, E5, R1, E15, E18, stage B, E30) or the budget/capacity/loss weighting
# under the same objective (E2, E11, E12, E13). T8 changes what the trunk is
# asked to represent, and it is justified by measurement rather than hope:
#
#   E24  heading sits 6.2x above its 4.4 deg irreducible floor (95% CI
#        [3.5, 5.4]); tilt only 2.4x above its own 15.4 deg floor.
#   E30  an oracle heading correction is worth +16.16 deg, and three different
#        readouts of the FROZEN trunk recover about 9% of it, across two head
#        types and seven training budgets.
#
# An absent feature cannot be read out. That is the one hypothesis the thirty-one
# closed experiments do not cover.
#
# WHY THIS IS NOT THE MICRO-OVERFIT THE PLAN ASKED FOR
# The plan called for an E3-style gate: can a trunk with a heading term fit
# heading on a handful of episodes? Run as stated it is uninformative -- the
# BASELINE alone reaches 1.30 deg of heading error on 2 episodes in 20 steps,
# exactly as E3's "one episode to 1.86 deg" predicts. Every arm passes and
# nothing is learned. T8's claim is about the representation, and that is only
# testable on data the model did not fit, so this trains on a modest set and
# reports heading error on HELD-OUT episodes.
#
# WHY THE TERM WEIGHTS ARE CALIBRATED, NOT CHOSEN
# At a hand-picked lambda = 1 the residual term's gradient measured 0.002x the
# baseline's -- 0.2%, i.e. inert. That is precisely how the six stability-loss
# configurations failed: a term that appears in the loss and never reaches the
# weights. Hand-tuning until something happens invites the opposite error, so
# each term is scaled at initialisation to a target fraction of the baseline
# gradient norm (--gradient-share, default 0.25). The achieved ratio is recorded
# per arm.
#
# WHY IT NEEDS THE LAB
# On MPS the run started at ~1 s/step and then degraded severely after a few
# hundred steps, with the machine 4.4 GB into swap. Instrumented with a
# 100-step heartbeat the pattern was unambiguous: step 200 at 3.5 min, then
# minutes of no progress with the process alive. The science is unaffected; it
# needs a box that is not paging.
#
# HOW TO READ THE RESULT -- in this order
#
#   1. gradient_ratio per arm. If it is near zero the heading term never reached
#      the weights and the run says NOTHING about heading -- it reproduces the
#      stability-loss failure. Re-run with a larger --gradient-share first.
#      This step is not optional.
#
#   2. HELD-OUT heading, arm against control. The fit-set numbers only show the
#      arms are training; this architecture memorises a small fit set whatever
#      the objective.
#        falls > 2 deg  -> the representation claim has something in it; a full
#                          training run is justified, and still has to clear
#                          E13's warning that fitting here has not generalised
#        flat           -> asking the trunk to encode heading does not make
#                          heading predictable. T8 closes.
#
#   3. HELD-OUT full error alongside it. A heading gain bought by making the
#      overall pose worse is not a gain.
#
# The arms: control (existing loss), residual (1 - cos(phi*) on the output),
# auxiliary (heading-bin classifier on the trunk's hidden state, so gradients
# shape the representation -- the arm that actually tests T8).
#
# Each arm's trunk is checkpointed, so E30's readout probe can be re-run on it
# afterwards. That is what separates "the representation changed" from "the
# output was shaped".
#
# Sealed test is never touched: train and validation splits only.

if ($#argv > 5) then
  echo "Usage: csh -f .../run_heading_gate.csh [dataset_root] [episodes] [steps] [run_name] [seed]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set EPISODES = 512
set STEPS = 4000
set RUNNAME = t8_heading_gate_v1
set SEED = 42

if ($#argv >= 1) then
  if ("$argv[1]" != "") set DATASET = "$argv[1]"
endif
if ($#argv >= 2) set EPISODES = "$argv[2]"
if ($#argv >= 3) set STEPS = "$argv[3]"
if ($#argv >= 4) set RUNNAME = "$argv[4]"
if ($#argv >= 5) set SEED = "$argv[5]"

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/experiments/rotation_rigid_prior_twopass_v1/config.json"
set OUTROOT = "$REPO/runs/$RUNNAME"
set OUT = "$OUTROOT/e32_gate.json"

# The trained single-head trunk every arm starts from. Override if the lab copy
# lives elsewhere.
set CHECKPOINT = "$REPO/runs/stage2/cells/K1/checkpoints/resume_K1_N1584_kabsch_geodesic.pt"
if ($?DMM_CHECKPOINT) set CHECKPOINT = "$DMM_CHECKPOINT"

set DEVICE = cuda
if ($?DMM_DEVICE) set DEVICE = "$DMM_DEVICE"

if (! -d "$DATASET") then
  echo "dataset root not found: $DATASET"
  exit 1
endif
foreach REQUIRED ("$MANIFEST" "$CONFIG" "$CHECKPOINT")
  if (! -f "$REQUIRED") then
    echo "required file not found: $REQUIRED"
    echo "  (set DMM_CHECKPOINT for the trained K=1 trunk)"
    exit 1
  endif
end

set PY = python
if (-x "$REPO/.venv/bin/python") set PY = "$REPO/.venv/bin/python"

setenv PYTHONPATH "$REPO/src":"$REPO"
setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True

mkdir -p "$OUTROOT"
echo "T8 heading gate starting `date`" >! "$OUTROOT/console.log"

if (-f "$OUT") then
  echo "$OUT already exists; move or remove it to re-run" |& tee -a "$OUTROOT/console.log"
  exit 1
endif

echo "dataset   $DATASET"      |& tee -a "$OUTROOT/console.log"
echo "trunk     $CHECKPOINT"   |& tee -a "$OUTROOT/console.log"
echo "episodes  $EPISODES  steps $STEPS  seed $SEED" |& tee -a "$OUTROOT/console.log"

$PY -u -m experiments.rotation_rigid_prior_twopass_v1.probes.e32_heading_gate \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" --output "$OUT" \
  --device "$DEVICE" --seed "$SEED" \
  --episodes "$EPISODES" --steps "$STEPS" --check-every 500 \
  --fit-eval 64 --holdout 128 --lr 1e-4 --gradient-share 0.25 \
  --arms control,residual,auxiliary \
  |& tee -a "$OUTROOT/console.log"

if ($status != 0) then
  echo "gate failed; see $OUTROOT/console.log"
  exit 1
endif

echo "" |& tee -a "$OUTROOT/console.log"
echo "NEXT: re-run E30's readout on each arm's trunk to tell a changed" |& tee -a "$OUTROOT/console.log"
echo "representation from a shaped output:" |& tee -a "$OUTROOT/console.log"
foreach ARM (control residual auxiliary)
  echo "  $PY -u -m experiments.rotation_rigid_prior_twopass_v1.probes.e30_heading_head \" |& tee -a "$OUTROOT/console.log"
  echo "    --dataset $DATASET --manifest $MANIFEST --device $DEVICE \" |& tee -a "$OUTROOT/console.log"
  echo "    --checkpoint $OUTROOT/checkpoints/t8_$ARM.pt \" |& tee -a "$OUTROOT/console.log"
  echo "    --cache $OUTROOT/features_$ARM.pt --epochs 20 --feature hidden \" |& tee -a "$OUTROOT/console.log"
  echo "    --output $OUTROOT/e30_readout_$ARM.json" |& tee -a "$OUTROOT/console.log"
end
echo "done `date`" |& tee -a "$OUTROOT/console.log"
