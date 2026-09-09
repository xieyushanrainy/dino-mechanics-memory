#!/bin/csh -f

# E16 / R1: matched Kabsch-versus-direct-9D final-head control.
# Arms run sequentially and independently. The sealed test is never loaded.

if ($#argv > 5) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/run_absolute_pose_head.csh [dataset_root] [episodes] [passes] [run_name] [seed]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set EPISODES = 100000
# Match the deployed trunk's approximately 16 passes per rigid episode: fewer
# passes would compare two undertrained heads rather than the plateau of record.
set PASSES = 16
set RUNNAME = absolute_pose_head_v1
set SEED = 42

if ($#argv >= 1) then
  if ("$argv[1]" != "") then
    set DATASET = "$argv[1]"
  endif
endif
if ($#argv >= 2) then
  set EPISODES = "$argv[2]"
endif
if ($#argv >= 3) then
  set PASSES = "$argv[3]"
endif
if ($#argv >= 4) then
  set RUNNAME = "$argv[4]"
endif
if ($#argv >= 5) then
  set SEED = "$argv[5]"
endif

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set OUTROOT = "$REPO/runs/$RUNNAME"
set DEVICE = cuda
if ($?DMM_DEVICE) then
  set DEVICE = "$DMM_DEVICE"
endif
set VALIDATION_EPISODES = 128
if ($?DMM_VALIDATION_EPISODES) then
  set VALIDATION_EPISODES = "$DMM_VALIDATION_EPISODES"
endif
set PY = python
if (-x "$REPO/.venv/bin/python") set PY = "$REPO/.venv/bin/python"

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

setenv PYTHONPATH "$REPO/src"
setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True
mkdir -p "$OUTROOT"
echo "E16 absolute-pose sweep starting `date`" >! "$OUTROOT/console.log"

$PY -m dino_mechanics_memory.cli audit "$MANIFEST" |& tee -a "$OUTROOT/console.log"
if ($status != 0) exit 1

foreach HEAD (kabsch direct9d)
 foreach CONTACT (off on)
  set ARM = "${HEAD}_contact_${CONTACT}"
  set ARMDIR = "$OUTROOT/$ARM"
  set OUT = "$ARMDIR/results.json"
  if (-f "$OUT") then
    echo "=== $ARM already complete; skipping $OUT ===" |& tee -a "$OUTROOT/console.log"
    continue
  endif
  mkdir -p "$ARMDIR"
  echo "=== $ARM start `date` ===" |& tee -a "$OUTROOT/console.log"
  $PY -m experiments.rotation_rigid_prior_twopass_v1.probes.e11_capacity_scaling \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --output "$OUT" --device "$DEVICE" --seed $SEED \
    --sizes "$EPISODES" --widths 128 --passes-per-episode $PASSES \
    --max-steps 40000 --arm baseline --rotation-head "$HEAD" \
    --contact-tokens "$CONTACT" \
    --validation-episodes $VALIDATION_EPISODES --curve-episodes 96 \
    --lr-patience 3 --min-lr 3e-5 --resume auto |& tee -a "$OUTROOT/console.log"
  if ($status != 0) then
    echo "=== $ARM FAILED; stopping sequence ===" |& tee -a "$OUTROOT/console.log"
    exit 1
  endif
  echo "=== $ARM done `date` ===" |& tee -a "$OUTROOT/console.log"
 end
end

set SUMMARY = "$OUTROOT/summary.txt"
$PY experiments/rotation_rigid_prior_twopass_v1/probes/lab/summarise_pose_contact_factorial.py \
  "$OUTROOT" |& tee "$SUMMARY"
if ($status != 0) exit 1

set BUNDLE = "$REPO/runs/${RUNNAME}_results.tgz"
tar czf "$BUNDLE" -C "$REPO/runs" "$RUNNAME"
echo "download this bundle for analysis:"
ls -lh "$BUNDLE"
