#!/bin/csh -f

# E12: does fitting degrade with dataset size once every episode gets the same
# amount of training?
#
# THE QUESTION THIS SETTLES
# The capacity sweep (runs/capacity_scaling_v2) gave every cell 8000 steps and
# found fit error rising with N:
#
#     N=  1   0.11 deg      N= 20   1.92 deg
#     N=  5   0.43 deg      N= 50  11.35 deg
#
# but a fixed step budget means larger N gets FEWER passes over each episode:
#
#     N=1 -> 8000 passes    N=50 -> 160 passes    N=1584 -> ~5 passes
#
# So that rise confounds "ran out of capacity" with "each example got less
# practice". Fixed steps was the right choice for comparing WIDTHS at one N --
# and that comparison stands: width 256 was never better than 128 and clearly
# worse at N=20 and N=50, so scaling the trunk up is ruled out. But it does not
# license reading the N-axis as a capacity curve.
#
# This run holds passes-per-episode FIXED at 160 (matching what N=50 received)
# and varies N, so every episode gets the same training regardless of how many
# there are. steps = 160 * N.
#
# HOW TO READ IT
#   fit error roughly FLAT across N  -> the full-dataset failure is a training
#       budget problem, not a model limit. The 209-epoch baseline gave each of
#       its 1584 episodes only ~16 passes; the fix is a much longer schedule.
#   fit error still CLIMBING with N -> a genuine scaling limit. Since width is
#       already ruled out, the answer would be inductive bias -- contact-aware
#       structure -- rather than a bigger or longer-trained model.
#
# Width 128 only. The capacity sweep ruled out 256, and it is 3x slower.
#
# Every cell trains for its full budget with LR halving on plateau; nothing is
# early-stopped, so the per-N comparison is like-for-like.

if ($#argv > 5) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/run_matched_passes.csh [dataset_root] [sizes] [passes] [max_steps] [run_name]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set SIZES = 20,50,100,200
set PASSES = 160
set MAXSTEPS = 40000
set RUNNAME = matched_passes_v1
set SEED = 42

if ($#argv >= 1) then
  set DATASET = "$argv[1]"
endif
if ($#argv >= 2) then
  set SIZES = "$argv[2]"
endif
if ($#argv >= 3) then
  set PASSES = "$argv[3]"
endif
if ($#argv >= 4) then
  set MAXSTEPS = "$argv[4]"
endif
if ($#argv >= 5) then
  set RUNNAME = "$argv[5]"
endif

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set OUTROOT = "$REPO/runs/$RUNNAME"
set OUT = "$OUTROOT/e12_matched_passes.json"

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

# Create the output directory and log BEFORE the audit, so `tail -F` has a file
# to attach to immediately rather than a minute in.
mkdir -p "$OUTROOT"
if (-f "$OUT") then
  echo "$OUT already exists; use a different run_name or remove it"
  exit 1
endif
echo "matched-passes sweep starting `date`" >! "$OUTROOT/console.log"
echo "  output=runs/$RUNNAME  sizes=$SIZES  passes/episode=$PASSES  device=$DEVICE" \
  |& tee -a "$OUTROOT/console.log"

echo "auditing frozen dataset contract" |& tee -a "$OUTROOT/console.log"
$PY -m dino_mechanics_memory.cli audit "$MANIFEST" |& tee -a "$OUTROOT/console.log"
if ($status != 0) then
  echo "dataset audit failed; refusing to run" |& tee -a "$OUTROOT/console.log"
  exit 1
endif

echo "=== matched-passes sweep start `date` ===" |& tee -a "$OUTROOT/console.log"
$PY -m experiments.rotation_rigid_prior_twopass_v1.probes.e11_capacity_scaling \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --output "$OUT" --device "$DEVICE" --seed $SEED \
  --sizes "$SIZES" --widths 128 \
  --passes-per-episode $PASSES --max-steps $MAXSTEPS \
  --converge-patience 0 --lr-patience 2 --min-lr 3e-5 \
  --validation-episodes 32 |& tee -a "$OUTROOT/console.log"
echo "=== matched-passes sweep done `date` ===" |& tee -a "$OUTROOT/console.log"

set BUNDLE = "$REPO/runs/${RUNNAME}_results.tgz"
tar czf "$BUNDLE" -C "$REPO/runs" "$RUNNAME"
echo
echo "=========================================================="
echo "download this for analysis:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo "=========================================================="
