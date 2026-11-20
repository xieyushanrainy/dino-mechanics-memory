#!/bin/csh -f

# E11 capacity scaling: does the trunk run out of CAPACITY, or fail to
# REPRESENT the mapping? Lab (CUDA) version of the MPS sweep.
#
# WHY THIS EXISTS
# E10 measured training error in eval mode at 47.9 deg against validation's
# 44.6 -- there is no generalisation gap, so the model does not fit data it has
# already seen. E8 puts the achievable floor at ~13-19 deg. The ~30 deg shortfall
# is therefore on the model side, and this separates the two remaining causes.
#
# WHAT THE LOCAL MPS SWEEP FOUND (width 128, 100 epochs per N)
#     N=1    fit  7.71   identity 27.53   gain 72%
#     N=5    fit 11.17   identity 39.97   gain 72%
#     N=20   fit 31.25   identity 52.31   gain 40%
#     N=50   fit 24.06   identity 53.51   gain 55%
#     N=1584 fit 47.90   identity 60.34   gain 21%   (E10, fully trained)
#
# Fitting quality holds at N<=5 and degrades as diversity grows. It does NOT
# collapse immediately from N=1, which rules out "cannot represent it at all".
# That points at capacity -- but two things were left open, and this run closes
# both:
#
#   1. WIDTH. Comparing 128 against 256 at the same N is the direct test. If
#      wider fits substantially better, capacity is the binding constraint and
#      the curve sizes the fix. If not, more parameters will not help.
#   NOTE: width 256 OOMed a 24 GB card on the first attempt because the probe
#   had gradient checkpointing disabled. The spatial graph message tensor is
#   1.02 GB per block at width 128 and 2.01 GB at 256, retained per block, so
#   four blocks at 256 is ~8 GB of activations alone. Checkpointing now
#   auto-enables above width 128, and an out-of-memory cell is recorded and
#   skipped rather than killing the sweep.
#
#   2. CONVERGENCE. The first attempt gave every cell a fixed 100 epochs. Three
#      of the four width-256 cells were still descending when that budget ran
#      out (N=5 was improving 39% per checkpoint), so their final errors were
#      undertrained, not capacity readings, and the width comparison was
#      meaningless. Matching epochs does not match convergence: at 4x the
#      parameters and the same learning rate, the wider model needs more steps.
#      The fix is EQUAL BUDGET, not equal convergence: every cell runs the same
#      number of steps, so the width comparison at a given N is like-for-like.
#      Early stopping is deliberately off -- it would give the two widths
#      different budgets and reintroduce the confound. The models do not need to
#      be fully converged, only comparably trained; LR halving on plateau lets
#      each get as close to its own plateau as the shared budget allows, and the
#      logged curve shows whether it flattened.
#
# READ: the gain% column, never raw fit error. The identity baseline climbs with
# N (27.5 -> 60.3) because larger subsets pull in harder episodes, so absolute
# errors are not comparable across N.
#
# The `val` column will look poor at small N. That is correct and not a defect:
# a model trained from scratch on 1-5 episodes cannot generalise. This probe
# measures FITTING; validation is context only.

if ($#argv > 5) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/run_capacity_scaling.csh [dataset_root] [sizes] [widths] [max_steps] [run_name]"
  echo "  sizes/widths are comma-separated, e.g. 1,5,20,50 and 128,256"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set SIZES = 1,5,20,50
set WIDTHS = 128,256
set MAXSTEPS = 12000
# Each attempt gets its own folder, so a crashed or partial earlier run cannot
# be mistaken for this one's output or block it.
set RUNNAME = capacity_scaling_v1
set SEED = 42

if ($#argv >= 1) then
  set DATASET = "$argv[1]"
endif
if ($#argv >= 2) then
  set SIZES = "$argv[2]"
endif
if ($#argv >= 3) then
  set WIDTHS = "$argv[3]"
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
set OUT = "$OUTROOT/e11_capacity_scaling.json"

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
if (-f "$OUT") then
  echo "$OUT already exists; move or remove it to re-run"
  exit 1
endif

echo "capacity sweep starting `date`" >! "$OUTROOT/console.log"
echo "auditing frozen dataset contract" |& tee -a "$OUTROOT/console.log"
$PY -m dino_mechanics_memory.cli audit "$MANIFEST" |& tee -a "$OUTROOT/console.log"
if ($status != 0) then
  echo "dataset audit failed; refusing to run" |& tee -a "$OUTROOT/console.log"
  exit 1
endif

echo "=== capacity scaling start `date` ==="
echo "    output=runs/$RUNNAME"
echo "    sizes=$SIZES widths=$WIDTHS max_steps=$MAXSTEPS device=$DEVICE"
echo "    equal budget: every cell runs $MAXSTEPS steps; LR halves on plateau"
$PY -m experiments.rotation_rigid_prior_twopass_v1.probes.e11_capacity_scaling \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --output "$OUT" --device "$DEVICE" --seed $SEED \
  --sizes "$SIZES" --widths "$WIDTHS" --max-steps $MAXSTEPS \
  --check-every 250 --converge-patience 0 --lr-patience 2 --min-lr 3e-5 \
  --validation-episodes 32 |& tee -a "$OUTROOT/console.log"
echo "=== capacity scaling done `date` ==="

set BUNDLE = "$REPO/runs/${RUNNAME}_results.tgz"
tar czf "$BUNDLE" -C "$REPO/runs" "$RUNNAME"
echo
echo "=========================================================="
echo "download this for analysis:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo "contains: e11_capacity_scaling.json (per-N fit errors and"
echo "          convergence curves) and console.log"
echo "=========================================================="
