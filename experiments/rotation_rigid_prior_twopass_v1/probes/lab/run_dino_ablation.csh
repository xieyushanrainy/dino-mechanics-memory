#!/bin/csh -f

# E15: does appearance (DINO) help rotation, on top of geometry?
#
# WHY THIS IS WORTH RUNNING
# The two-pass rotation trunk is handed `dino` and `dino_valid` and never reads
# either. Confirmed by inspection: its forward touches only x0, x1, input_mask,
# dt, gravity, floor_z, the neighbour graph and the rest-edge geometry. So EVERY
# rotation experiment in this investigation -- the 209-epoch baseline, E3, E4,
# E5, E11, E12, E13 -- ran on a model blind to appearance. (The deployed V4
# trunk does use DINO via PointDINOProjection; this experiment trunk dropped it.)
#
# The honest counter-argument: the point cloud already IS the shape, so
# curvature and which-corner-protrudes are already available. What appearance
# uniquely adds is MATERIAL -- and material governs restitution and friction,
# which is the post-contact regime where E6 localised ~75% of the error. E1 also
# showed the material gate classifies perfectly from DINO alone, so the signal
# is definitely present and definitely unused here.
#
# WHAT TO JUDGE IT ON
# VALIDATION, not fit. E13 established that training error can be driven down
# 11 degrees with validation completely flat, so a better fit proves nothing.
# Validation has never moved from 43-45 deg across every intervention tried; the
# question is whether appearance moves it.
#
# Two arms, identical in every other respect -- same seed, same episodes, same
# budget, same LR schedule:
#     geometry   visual_dim=0    (the current trunk)
#     appearance visual_dim=32   (+31,584 parameters, +2.4%)
#
# E13 showed validation is flat from ~2.5 passes onward, so a long run is not
# needed to read the validation level. 20 passes over the full rigid set is
# 31,680 steps, about 2.6 h per arm at the measured 0.29 s/step.
#
# Gradient checkpointing is forced ON. At width 128 the graph message tensor is
# 1.02 GB per block and four are retained without it -- fine on an empty card,
# fatal when anything else shares the GPU, which is what killed the first
# attempt. The recompute costs ~30% throughput and removes the failure mode.
#
# RESUMABLE UNDER DISRUPTION. Training state is written atomically (temp file +
# rename) at every checkpoint, so even SIGKILL or a reboot cannot leave a torn
# file. Rerunning the SAME command continues from the last checkpoint; verified
# across two successive `kill -9` events with an unbroken loss curve. A finished
# arm is skipped on rerun, so only the incomplete one resumes.

if ($#argv > 4) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/run_dino_ablation.csh [dataset_root] [passes] [arms] [run_name]"
  echo "  arms: both | geometry | appearance"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set PASSES = 20
set ARMS = both
set RUNNAME = dino_ablation_v1
set SEED = 42

if ($#argv >= 1) then
  set DATASET = "$argv[1]"
endif
if ($#argv >= 2) then
  set PASSES = "$argv[2]"
endif
if ($#argv >= 3) then
  set ARMS = "$argv[3]"
endif
if ($#argv >= 4) then
  set RUNNAME = "$argv[4]"
endif

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set OUTROOT = "$REPO/runs/$RUNNAME"

set DEVICE = cuda
if ($?DMM_DEVICE) then
  set DEVICE = "$DMM_DEVICE"
endif

# Create the log before any check, so a failure is never invisible to a caller
# that redirected stdout away.
mkdir -p "$OUTROOT"
echo "dino ablation starting `date`" >>! "$OUTROOT/console.log"

if (! -d "$DATASET") then
  echo "dataset root not found: $DATASET" |& tee -a "$OUTROOT/console.log"
  exit 1
endif
foreach REQUIRED ("$MANIFEST" "$CONFIG")
  if (! -f "$REQUIRED") then
    echo "required file not found: $REQUIRED" |& tee -a "$OUTROOT/console.log"
    exit 1
  endif
end

set PY = python
if (-x "$REPO/.venv/bin/python") set PY = "$REPO/.venv/bin/python"

setenv PYTHONPATH "$REPO/src"
setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True

echo "  output=runs/$RUNNAME  passes/episode=$PASSES  arms=$ARMS  device=$DEVICE" \
  |& tee -a "$OUTROOT/console.log"
echo "auditing frozen dataset contract" |& tee -a "$OUTROOT/console.log"
$PY -m dino_mechanics_memory.cli audit "$MANIFEST" |& tee -a "$OUTROOT/console.log"
if ($status != 0) then
  echo "dataset audit failed; refusing to run" |& tee -a "$OUTROOT/console.log"
  exit 1
endif

if ("$ARMS" == both) then
  set LIST = (geometry appearance)
else
  set LIST = ($ARMS)
endif

foreach ARM ($LIST)
  if ("$ARM" == geometry) then
    set VDIM = 0
  else
    set VDIM = 32
  endif
  set OUT = "$OUTROOT/e15_$ARM.json"
  if (-f "$OUT") then
    echo "=== $ARM already complete, skipping ===" |& tee -a "$OUTROOT/console.log"
    continue
  endif
  echo "=== $ARM (visual_dim=$VDIM) start `date` ===" |& tee -a "$OUTROOT/console.log"
  $PY -m experiments.rotation_rigid_prior_twopass_v1.probes.e11_capacity_scaling \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --output "$OUT" --device "$DEVICE" --seed $SEED \
    --sizes 100000 --widths 128 --visual-dim $VDIM \
    --passes-per-episode $PASSES --max-steps 400000 \
    --check-every 2000 --curve-episodes 128 --validation-episodes 64 \
    --converge-patience 0 --lr-patience 3 --min-lr 3e-5 --resume auto \
    --gradient-checkpointing on \
    |& tee -a "$OUTROOT/console.log"
  echo "=== $ARM done `date` ===" |& tee -a "$OUTROOT/console.log"
end

set BUNDLE = "$REPO/runs/${RUNNAME}_results.tgz"
tar czf "$BUNDLE" --exclude='*.pt' -C "$REPO/runs" "$RUNNAME"
echo
echo "=========================================================="
echo "download this for analysis:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo
echo "judge on the VALIDATION curve, not fit: E13 showed fit can fall 11 deg"
echo "with validation dead flat. Validation has never left 43-45 deg."
echo "=========================================================="
