#!/bin/csh -f

# STAGE 2: does the mixture-head result replicate at scale, and does it scale
# with K? Full rigid pool, K = 1,2,3,5,8, one cell per K.
#
# WHY THIS IS THE FOUNDATION
# Everything downstream rests on E15, and E15 is one K, one seed, 200 of 1584
# episodes. This runs the whole pool at 16 passes per episode -- matching the R1
# run so the numbers sit on the same scale -- and sweeps K.
#
# A dose-response is the point. One K=5 cell that improves is suggestive; best-
# of-K falling monotonically in K is what a multimodal target looks like, and a
# FLAT curve across five values of K would be far stronger evidence against the
# whole diagnosis than a single point could ever be. Either outcome is worth the
# GPU time.
#
# READ THE OUTPUT IN THIS ORDER
#   1. mode_spread_degrees per cell. Near zero means the heads collapsed into
#      duplicates and that cell tested nothing.
#   2. validation_min_error_degrees against the K=1 cell.
#   3. the jitter null (run_stage2_nulls below). min-over-K is a biased
#      statistic and the numbers are not interpretable without it.
#
# RESTART SAFETY
# Re-run this exact command after an interruption; it continues. A cell is
# skipped only if its result file exists AND parses AND says complete:true --
# an interrupted cell that wrote a partial file is rerun rather than silently
# skipped. Within a cell the probe reloads model, optimiser, LR state and curve
# from its own checkpoint, so an interruption costs one checkpoint interval.
#
# Progress at any time:
#   python .../lab/stage_status.py runs/stage2_dose_response --cells K1,K2,K3,K5,K8
#
# Sealed test is never touched.

if ($#argv > 4) then
  echo "Usage: csh -f .../run_stage2_dose_response.csh [dataset_root] [heads] [passes] [run_name]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set HEADS = 1,2,3,5,8
set PASSES = 16
set RUNNAME = stage2_dose_response
set SEED = 42
# Large enough to mean "the whole rigid pool"; the probe clamps to what exists.
set EPISODES = 100000

if ($#argv >= 1) then
  if ("$argv[1]" != "") then
    set DATASET = "$argv[1]"
  endif
endif
if ($#argv >= 2) then
  set HEADS = "$argv[2]"
endif
if ($#argv >= 3) then
  set PASSES = "$argv[3]"
endif
if ($#argv >= 4) then
  set RUNNAME = "$argv[4]"
endif

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set OUTROOT = "$REPO/runs/$RUNNAME"
set CELLS = "$OUTROOT/cells"
set PROBE = experiments.rotation_rigid_prior_twopass_v1.probes.e15_mixture_head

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

# Created before anything can fail, so an early exit is still diagnosable.
mkdir -p "$OUTROOT" "$CELLS" "$OUTROOT/checkpoints"
echo "=== stage 2 invoked `date` ===" >>! "$OUTROOT/console.log"

# The audit is cheap and guards against a silently changed dataset between
# restarts -- exactly the thing a rebooted lab machine could hand us.
$PY -m dino_mechanics_memory.cli audit "$MANIFEST" |& tee -a "$OUTROOT/console.log"
if ($status != 0) then
  echo "dataset audit failed; refusing to run" |& tee -a "$OUTROOT/console.log"
  exit 1
endif

set CELLNAMES = ""
foreach K (`echo $HEADS | tr ',' ' '`)
  set CELLNAMES = "${CELLNAMES}K${K},"
end
echo "cells: $CELLNAMES" |& tee -a "$OUTROOT/console.log"

foreach K (`echo $HEADS | tr ',' ' '`)
  set CELL = "K$K"
  set RESULT = "$CELLS/$CELL.json"

  # Three conditions, not one. An interrupted run once wrote an empty results
  # list here and an existence-only check skipped that cell forever after.
  set DONE = 0
  if (-f "$RESULT") then
    $PY -c "import json,sys; d=json.load(open('$RESULT')); sys.exit(0 if d.get('complete') is True and d.get('results') else 1)" >& /dev/null
    if ($status == 0) set DONE = 1
  endif
  if ($DONE == 1) then
    echo "  $CELL already complete -- skipping" |& tee -a "$OUTROOT/console.log"
    continue
  endif
  if (-f "$RESULT") then
    echo "  $CELL result present but incomplete -- rerunning" |& tee -a "$OUTROOT/console.log"
  endif

  echo "=== $CELL start `date` ===" |& tee -a "$OUTROOT/console.log"
  $PY -u -m $PROBE \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --output "$RESULT" --device "$DEVICE" --seed $SEED \
    --heads "$K" --episodes $EPISODES --passes-per-episode $PASSES \
    --max-steps 40000 --epsilon 0.05 --lr 5e-4 \
    --validation-episodes 128 --curve-episodes 96 \
    --lr-patience 3 --min-lr 3e-5 --resume auto |& tee -a "$OUTROOT/console.log"
  if ($status != 0) then
    echo "  $CELL exited non-zero; leaving it rerunnable and continuing" |& tee -a "$OUTROOT/console.log"
  endif
  echo "=== $CELL end `date` ===" |& tee -a "$OUTROOT/console.log"
end

echo
$PY "$REPO/experiments/rotation_rigid_prior_twopass_v1/probes/lab/stage_status.py" \
  "$OUTROOT" --cells `echo $CELLNAMES | sed 's/,$//'` |& tee -a "$OUTROOT/console.log"

set BUNDLE = "$REPO/runs/${RUNNAME}_results.tgz"
tar czf "$BUNDLE" -C "$REPO/runs" "$RUNNAME" --exclude='*.pt'
echo
echo "=========================================================="
echo "download for analysis (checkpoints excluded, so re-running"
echo "this launcher in the lab still resumes):"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo
echo "NEXT: the jitter null, without which min-over-K is not"
echo "interpretable. For each completed K>1 cell:"
echo "  $PY -m experiments.rotation_rigid_prior_twopass_v1.probes.e15_null_control \"
echo "    --dataset ... --manifest ... --config ... --heads <K> \"
echo "    --checkpoint runs/$RUNNAME/checkpoints/resume_K1_N<N>.pt \"
echo "    --output runs/$RUNNAME/cells/null_K<K>.json"
echo "=========================================================="
