#!/bin/csh -f

# Integrated angular-velocity trunk vs its matched control, run to convergence.
#
# Hypothesis (docs/ROTATION_BOTTLENECK_PROBE_RESULTS_V1.md section 7.2): the
# deployed trunk predicts 59 independent absolute orientations, so it has no way
# to express "tumble, impact, settle" and defaults to a flat 0.4-1.0 deg/frame
# against a target running 8.0 -> 0.6. This arm instead predicts a per-frame
# angular velocity and integrates it:
#
#     omega_t = gate_t * omega_observed + delta_t
#     R_t     = R_{t-1} @ Exp(omega_t)
#
# It differs from the failed E4 omega_residual arm in that the network CONTROLS
# omega at every step rather than being handed a fixed divergent prior to cancel.
#
# Single-episode evidence that the mechanism works (local, MPS, 400 steps):
# rotation error 76.45 -> 46.09 deg while the gate separated by horizon --
# gate[first 10 frames] 0.978, gate[last 10] 0.709. It keeps spinning early and
# damps late, which is the behaviour the whole hypothesis rests on.
#
# ARMS
#   control          twopass model, baseline loss   (the comparison point)
#   omega            omega model,   baseline loss   (isolates architecture)
#   omega_angular    omega model,   angular_scale=0.05 loss
#                    (E2 showed the stock angular terms are 0.36% of the
#                     objective at the pi normalisation; rescaling is what makes
#                     omega actually supervised, which only matters now that
#                     omega is what the model predicts)
#
# Run at least `control,omega_angular`. A single arm proves nothing: the control
# must be retrained here because the existing 8-epoch numbers are a different
# device, length and validation prefix.
#
# WATCH: predicted_step_speed vs target_step_speed, and omega_gate_last10, in
# validation_metrics. Rotation error alone will not tell you whether angular
# dynamics were learned; those three will.

if ($#argv > 6) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/train_rotation_omega_integrated.csh [dataset_root] [arms] [epochs] [patience] [draws] [max_batches]"
  echo "  arms: all | control | omega | omega_angular   (comma-separated)"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set REQUESTED = all
set EPOCHS = 200
set PATIENCE = 20
set DRAWS = 120
# Caps batches per epoch. The train loader draws exactly $DRAWS batches, so this
# only bites when max_batches < draws; its real effect is capping the
# 416-rollout validation walk. Held at 120 so every arm is scored on an
# identical fixed prefix -- early stopping keys off that score. Pass 0 for the
# unbiased full validation, at ~3.5x the per-epoch validation cost.
set MAXB = 120
set SEED = 42
# Lab default. Override for a local dry run: setenv DMM_DEVICE mps
set DEVICE = cuda
if ($?DMM_DEVICE) then
  set DEVICE = "$DMM_DEVICE"
endif

if ($#argv >= 1) then
  set DATASET = "$argv[1]"
endif
if ($#argv >= 2) then
  set REQUESTED = "$argv[2]"
endif
if ($#argv >= 3) then
  set EPOCHS = "$argv[3]"
endif
if ($#argv >= 4) then
  set PATIENCE = "$argv[4]"
endif
if ($#argv >= 5) then
  set DRAWS = "$argv[5]"
endif
if ($#argv >= 6) then
  set MAXB = "$argv[6]"
endif

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set OUTROOT = "$REPO/runs/rotation_omega_integrated_v1"

if (! -d "$DATASET") then
  echo "dataset root not found: $DATASET"
  exit 1
endif
if (! -f "$MANIFEST") then
  echo "manifest not found: $MANIFEST"
  exit 1
endif
if (! -f "$CONFIG") then
  echo "config not found: $CONFIG"
  exit 1
endif

set PY = python
if (-x "$REPO/.venv/bin/python") set PY = "$REPO/.venv/bin/python"

setenv PYTHONPATH "$REPO/src"
setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True

echo "auditing frozen dataset contract"
$PY -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) then
  echo "dataset audit failed; refusing to train"
  exit 1
endif

if ("$REQUESTED" == all) then
  set ARMS = (control omega omega_angular)
else
  set ARMS = `echo "$REQUESTED" | tr ',' ' '`
endif

mkdir -p "$OUTROOT"

foreach ARM ($ARMS)
  switch ($ARM)
    case control:
      set MODEL = twopass
      set VARIANT = baseline
      breaksw
    case omega:
      set MODEL = omega
      set VARIANT = omega_baseline_loss
      breaksw
    case omega_angular:
      set MODEL = omega
      set VARIANT = omega_angular
      breaksw
    default:
      echo "unknown arm: $ARM"
      exit 2
  endsw

  set OUT = "$OUTROOT/$ARM/seed$SEED"
  if (-f "$OUT/complete.json") then
    echo "=== $ARM already complete, skipping ==="
    continue
  endif
  if (-f "$OUT/best.pt" && ! -f "$OUT/latest.pt") then
    echo "$OUT holds best.pt without latest.pt; refusing an unsafe resume"
    exit 1
  endif
  mkdir -p "$OUT"

  echo "=== $ARM (model=$MODEL variant=$VARIANT) start `date` ==="
  $PY -m experiments.rotation_rigid_prior_twopass_v1.probes.e5_omega_integrated \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --model "$MODEL" --arm "$VARIANT" --device "$DEVICE" --seed $SEED \
    --epochs $EPOCHS --patience $PATIENCE --draws $DRAWS --max-batches $MAXB \
    --output "$OUT" |& tee "$OUT/train.log"
  # $status after a pipe is tee's, not python's, so completion is judged by the
  # complete.json that _fit writes. A failed arm leaves its train.log behind for
  # diagnosis and the sweep continues to the next arm.
  if (-f "$OUT/complete.json") then
    echo "=== $ARM done `date` (completed) ==="
  else
    echo "=== $ARM done `date` (DID NOT COMPLETE - see $OUT/train.log) ==="
  endif
end

echo
echo "summary:"
set SUMMARY = "$OUTROOT/summary.txt"
$PY "$REPO/experiments/rotation_rigid_prior_twopass_v1/probes/lab/summarise_omega_integrated.py" \
  --run "$OUTROOT" --seed $SEED --json "$OUTROOT/summary.json" |& tee "$SUMMARY"

# Compact bundle for download and offline analysis. Checkpoints are excluded:
# best.pt/latest.pt are ~5/16 MB per arm and the analysis lives entirely in the
# per-epoch histories. Keep the checkpoints on the lab box; ship this.
set BUNDLE = "$REPO/runs/rotation_omega_integrated_v1_results.tgz"
tar czf "$BUNDLE" --exclude='*.pt' -C "$REPO/runs" rotation_omega_integrated_v1
echo
echo "=========================================================="
echo "download this for analysis:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo "contains: per-epoch history.json and complete.json for every arm,"
echo "          summary.txt, summary.json, and per-arm train.log"
echo "=========================================================="
