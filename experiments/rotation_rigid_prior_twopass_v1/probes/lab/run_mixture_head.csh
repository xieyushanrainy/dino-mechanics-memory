#!/bin/csh -f

# E15 / R2a: does a K-way winner-take-all head escape the 43-45 deg plateau?
# Lab (CUDA) version of the MPS run in runs/e15_mixture_head_v1.
#
# WHY THIS EXISTS
# E9-E13 failed to move validation off 43-45 deg with capacity (4x params was
# WORSE), loss metric (chordal +0.12), cohort weighting (+0.29), training
# length, a perfect contact-timing oracle (0.9), two angular parameterisations,
# or rotational symmetry. E8 measured the target's own irreducible spread at
# 18.6 deg, so ~25 deg is addressable and none of those interventions touched it.
#
# The world-model literature names a mechanism that predicts exactly that
# signature: a deterministic predictor under a pointwise regression loss
# converges to the CONDITIONAL MEAN of a multimodal target. The mean then IS the
# correct minimiser of our objective, so better optimisation finds it more
# precisely and never leaves it -- which is what every probe above measured.
#
# It also predicts the other failure. The conditional mean of "topples left" and
# "topples right" is "balanced on edge" -- the impossible-balance resting pose
# the renders showed. If this is right, the plateau and the balance poses are
# ONE bug.
#
# WHAT THIS ADDS OVER THE LOCAL RUN
# The MPS run compares K=1 against K=5 on 200 episodes. This runs the full rigid
# pool with a DOSE-RESPONSE curve in K. That distinction matters: a single
# K=5 point that improves is suggestive, but best-of-K falling monotonically
# with K is what multimodality actually looks like, and a flat curve across four
# values of K is much stronger evidence against the hypothesis than one point.
#
# HOW TO READ THE RESULT -- in this order, the first step is not optional
#
#   1. mode_spread_degrees. If it is near zero the K heads collapsed into
#      duplicates, winner-take-all never ran, and a flat best-of-K says NOTHING.
#      This is the standard failure of WTA training and the run is void without
#      checking it.
#
#   2. validation_min_error_degrees across K, against K=1's
#      validation_error_degrees.
#        falls with K   -> mean collapse confirmed; R2b (generative head) is
#                          justified and the loss function is the bottleneck
#        flat           -> mean collapse is NOT the mechanism; do NOT build R2b
#
#   3. validation_error_degrees at K>1 is the mixture's committed single pose
#      (chordal mean of the K heads). Expect it to STAY near the plateau even
#      when min-over-K falls. That is the mean-collapse signature itself, not a
#      failure of the run.
#
# CAPACITY IS CONTROLLED. The K heads share the body MLP and split only the two
# output projections: K=8 adds ~8k parameters to a ~1.3M model. E11 found 4x
# capacity made things worse, so any gain here is not "more parameters".
#
# Sealed test is never touched: train and validation splits only.
#
# For a second seed, rerun with a different SEED and RUNNAME:
#   csh -f .../run_mixture_head.csh "" 1,3,5,8 1584 10 mixture_head_v1_seed123 123

if ($#argv > 6) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/run_mixture_head.csh [dataset_root] [heads] [episodes] [passes] [run_name] [seed]"
  echo "  heads is comma-separated, e.g. 1,3,5,8 -- ALWAYS include 1 as the control"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set HEADS = 1,3,5,8
# Large enough to mean "the whole rigid pool"; the probe clamps to what exists.
set EPISODES = 100000
set PASSES = 10
set RUNNAME = mixture_head_v1
set SEED = 42

if ($#argv >= 1) then
  if ("$argv[1]" != "") then
    set DATASET = "$argv[1]"
  endif
endif
if ($#argv >= 2) then
  set HEADS = "$argv[2]"
endif
if ($#argv >= 3) then
  set EPISODES = "$argv[3]"
endif
if ($#argv >= 4) then
  set PASSES = "$argv[4]"
endif
if ($#argv >= 5) then
  set RUNNAME = "$argv[5]"
endif
if ($#argv >= 6) then
  set SEED = "$argv[6]"
endif

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set OUTROOT = "$REPO/runs/$RUNNAME"
set OUT = "$OUTROOT/e15_mixture_head.json"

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

# The log is created before anything can fail, so an early exit is still
# diagnosable instead of leaving an empty directory.
mkdir -p "$OUTROOT"
echo "mixture head sweep starting `date`" >! "$OUTROOT/console.log"

# The probe resumes a cell from its own checkpoint, so an existing results file
# is a completed sweep rather than something to clobber.
if (-f "$OUT") then
  echo "$OUT already exists; move or remove it to re-run" |& tee -a "$OUTROOT/console.log"
  exit 1
endif

echo "auditing frozen dataset contract" |& tee -a "$OUTROOT/console.log"
$PY -m dino_mechanics_memory.cli audit "$MANIFEST" |& tee -a "$OUTROOT/console.log"
if ($status != 0) then
  echo "dataset audit failed; refusing to run" |& tee -a "$OUTROOT/console.log"
  exit 1
endif

echo "=== mixture head start `date` ===" |& tee -a "$OUTROOT/console.log"
echo "    output=runs/$RUNNAME  seed=$SEED  device=$DEVICE" |& tee -a "$OUTROOT/console.log"
echo "    heads=$HEADS episodes=$EPISODES passes/episode=$PASSES" |& tee -a "$OUTROOT/console.log"
echo "    read mode_spread_degrees BEFORE the error columns" |& tee -a "$OUTROOT/console.log"
$PY -m experiments.rotation_rigid_prior_twopass_v1.probes.e15_mixture_head \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --output "$OUT" --device "$DEVICE" --seed $SEED \
  --heads "$HEADS" --episodes $EPISODES --passes-per-episode $PASSES \
  --max-steps 40000 --epsilon 0.05 --lr 5e-4 \
  --validation-episodes 128 --curve-episodes 96 \
  --lr-patience 3 --min-lr 3e-5 --resume auto |& tee -a "$OUTROOT/console.log"
echo "=== mixture head done `date` ===" |& tee -a "$OUTROOT/console.log"

set BUNDLE = "$REPO/runs/${RUNNAME}_results.tgz"
tar czf "$BUNDLE" -C "$REPO/runs" "$RUNNAME"
echo
echo "=========================================================="
echo "download this for analysis:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo "contains: e15_mixture_head.json (per-K committed error, best-of-K"
echo "          error, mode spread, and per-checkpoint curves) and console.log"
echo "=========================================================="
