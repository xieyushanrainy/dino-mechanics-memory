#!/bin/csh -f

# Hands-off entry point: runs stages 2 -> 3 -> 4 in priority order.
#
# Re-run this EXACT command after any interruption and it continues from where
# it stopped. A cell is skipped only if its results.json exists, parses, and
# says complete:true; within a cell the probe reloads model, optimiser, LR
# state and curve, so a restart costs one checkpoint interval.
#
#   csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/run_all_stages.csh
#   csh -f ... run_all_stages.csh "" 2        # stage 2 only
#   csh -f ... run_all_stages.csh "" 2,3,4 16 # explicit passes per episode
#
# Progress at any time, without reading logs:
#   python .../lab/stage_status.py runs/stage2
#
# Sealed test is never touched by any stage.

if ($#argv > 3) then
  echo "Usage: csh -f .../run_all_stages.csh [dataset_root] [stages] [passes]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set STAGES = 2,3,4
set PASSES = 16

if ($#argv >= 1) then
  if ("$argv[1]" != "") then
    set DATASET = "$argv[1]"
  endif
endif
if ($#argv >= 2) then
  set STAGES = "$argv[2]"
endif
if ($#argv >= 3) then
  set PASSES = "$argv[3]"
endif

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set RUNNER = "$REPO/experiments/rotation_rigid_prior_twopass_v1/probes/lab/run_all_stages.py"

set DEVICE = cuda
if ($?DMM_DEVICE) then
  set DEVICE = "$DMM_DEVICE"
endif

if (! -d "$DATASET") then
  echo "dataset root not found: $DATASET"
  exit 1
endif
foreach REQUIRED ("$MANIFEST" "$CONFIG" "$RUNNER")
  if (! -f "$REQUIRED") then
    echo "required file not found: $REQUIRED"
    exit 1
  endif
end

set PY = python
if (-x "$REPO/.venv/bin/python") set PY = "$REPO/.venv/bin/python"

setenv PYTHONPATH "$REPO/src"
setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True

# Guards against a dataset that changed under us between lab restarts -- the
# one thing a rebooted machine could silently hand back different.
echo "auditing frozen dataset contract"
$PY -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) then
  echo "dataset audit failed; refusing to run"
  exit 1
endif

$PY -u "$RUNNER" --dataset "$DATASET" --manifest "$MANIFEST" \
  --config "$CONFIG" --device "$DEVICE" --stages "$STAGES" --passes "$PASSES"
set CODE = $status

# Bundle without checkpoints, so downloading results never breaks resume here.
foreach STAGE (`echo $STAGES | tr ',' ' '`)
  if (-d "$REPO/runs/stage$STAGE") then
    tar czf "$REPO/runs/stage${STAGE}_results.tgz" -C "$REPO/runs" \
      "stage$STAGE" --exclude='*.pt'
    echo "bundled runs/stage${STAGE}_results.tgz"
  endif
end
exit $CODE
