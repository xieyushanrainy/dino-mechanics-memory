#!/bin/csh -f

# Stage-2 angular contact expert (P0.4 + P1.6), run in the lab.
#
# WHAT THIS ADDRESSES
# The selected V3 rigid expert is trained linear-only: axis_angle is zero at
# initialisation and never unfrozen, so angle_delta == 0 and R_expert ==
# R_global for every frame. The router then returns global rotation
# unconditionally (material_routed_contact.py:116). Nothing downstream of the
# trunk can alter orientation, and the non-penetration safeguard is a pure
# translation, so the body is lifted clear of the plane at whatever orientation
# the trunk produced -- the "settles at an implausible angle" symptom.
#
# Measured baseline of that symptom (validation, rigid, linear-only expert):
#   rotation                48.2145 deg      late rotation      56.8172 deg
#   angular velocity error   0.0450          false floating      0.0336
#   penetration              0.0000          support margin      1.7519
#   unstable rest fraction   0.4661   <- COM outside the contact footprint
#   panels: floor 41.97 | single 43.57 | edge 58.79 | corner 90.03
#
# This stage resumes the selected linear checkpoint and unfreezes ONLY
# angular_recurrent, axis_angle and angular_activation. The linear path stays
# frozen, so COM behaviour is preserved bit-for-bit and any regression is
# attributable to rotation alone. The objective is unified_contact_loss plus a
# static-stability term (nothing in the repository currently asks whether a
# resting pose is supportable).
#
# THIS HAS FAILED ONCE BEFORE. The removed angular corrector bought 2.36 deg of
# post-contact rotation while raising false floating from 3.97% to 15.39%, and
# made the corner panel worse (96.095 -> 98.674). Watch false floating and the
# corner panel as closely as rotation. The difference this time is the stability
# objective, which the earlier attempt did not have.
#
# PROMOTION GATES (all must hold before this replaces anything):
#   - unstable_rest_fraction improves materially from 0.4661
#   - support_margin moves toward 1.0 from 1.7519
#   - false_floating_rate no worse than 0.0336
#   - penetration_fraction stays 0.0000
#   - rotation_degrees does not regress from 48.2145
#   - no boundary panel regresses by more than 2 deg
#   - the corner panel improves rather than repeating the earlier regression
#   - repeats on a second seed
#
# NOTE: promoting this ALSO requires the router change in
# experiments/angular_contact_expert_v1/routed_path.py. Once angle_delta is
# nonzero, returning the expert's position beside the global rotation describes
# two different poses; that class routes rotation with position and com and
# asserts they agree.

if ($#argv > 4) then
  echo "Usage: csh -f experiments/angular_contact_expert_v1/lab/train_angular_contact_expert.csh [dataset_root] [epochs] [seed] [stability_weight]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set EPOCHS = 120
set SEED = 42
set STABILITY = 2.0

if ($#argv >= 1) then
  set DATASET = "$argv[1]"
endif
if ($#argv >= 2) then
  set EPOCHS = "$argv[2]"
endif
if ($#argv >= 3) then
  set SEED = "$argv[3]"
endif
if ($#argv >= 4) then
  set STABILITY = "$argv[4]"
endif

set REPO = `pwd`
set MANIFEST = "$REPO/data/manifests/rigid_multiboundary_v2.json"
set CONFIG = "$REPO/config/rigid_multiboundary_v2.json"
set GLOBAL = "$REPO/runs/official_rigid_multiboundary_v2/global/seed42/best.pt"
set LINEAR = "$REPO/runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt"
set OUTROOT = "$REPO/runs/angular_contact_expert_v1"
set OUT = "$OUTROOT/seed$SEED"
set MIGRATED = "$REPO/runs/migrated_v4_stack/global_seed42_migrated.pt"

set DEVICE = cuda
if ($?DMM_DEVICE) then
  set DEVICE = "$DMM_DEVICE"
endif

foreach REQUIRED ("$MANIFEST" "$CONFIG" "$GLOBAL" "$LINEAR")
  if (! -f "$REQUIRED") then
    echo "required file not found: $REQUIRED"
    exit 1
  endif
end
if (! -d "$DATASET") then
  echo "dataset root not found: $DATASET"
  exit 1
endif

set PY = python
if (-x "$REPO/.venv/bin/python") set PY = "$REPO/.venv/bin/python"

setenv PYTHONPATH "$REPO/src"
setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True

# Commit 2633b68 narrowed the initial node encoder from 22 to 20 inputs, so the
# deployed global trunk cannot be loaded at HEAD. The migration folds the two
# removed duplicate mask columns into the bias and is exactly equivalent on
# masked output; it does not retrain or alter behaviour.
if (! -f "$MIGRATED") then
  echo "migrating the frozen global trunk for the 20-input encoder at HEAD"
  mkdir -p "$REPO/runs/migrated_v4_stack"
  $PY "$REPO/experiments/rotation_rigid_prior_twopass_v1/probes/migrate_input_mask_checkpoint.py" \
    --checkpoint "$GLOBAL" --output "$MIGRATED"
  if ($status != 0) then
    echo "global trunk migration failed; refusing to train"
    exit 1
  endif
endif

echo "auditing frozen dataset contract"
$PY -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) then
  echo "dataset audit failed; refusing to train"
  exit 1
endif

if (-f "$OUT/complete.json") then
  echo "$OUT already complete; remove it to retrain"
else
  if (-f "$OUT/best.pt" && ! -f "$OUT/latest.pt") then
    echo "$OUT holds best.pt without latest.pt; refusing an unsafe resume"
    exit 1
  endif
  mkdir -p "$OUT"
  echo "=== angular stage start `date` ==="
  $PY -m experiments.angular_contact_expert_v1.train \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --global-checkpoint "$MIGRATED" --linear-checkpoint "$LINEAR" \
    --output "$OUT" --seed $SEED --device "$DEVICE" \
    --epochs $EPOCHS --draws 120 --lr 1e-4 --patience 20 \
    --stability-weight $STABILITY |& tee "$OUT/train.log"
  if (-f "$OUT/complete.json") then
    echo "=== angular stage done `date` (completed) ==="
  else
    echo "=== angular stage done `date` (DID NOT COMPLETE - see $OUT/train.log) ==="
  endif
endif

echo
echo "evaluating angular against the deployed linear-only expert"
$PY -m experiments.angular_contact_expert_v1.evaluate \
  --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
  --global-checkpoint "$MIGRATED" --linear-checkpoint "$LINEAR" \
  --angular-checkpoint "$OUT/best.pt" \
  --output "$OUTROOT/evaluation_seed$SEED.json" \
  --device "$DEVICE" |& tee "$OUTROOT/evaluation_seed$SEED.txt"

set BUNDLE = "$REPO/runs/angular_contact_expert_v1_results.tgz"
tar czf "$BUNDLE" --exclude='*.pt' -C "$REPO/runs" angular_contact_expert_v1
echo
echo "=========================================================="
echo "download this for analysis:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo "=========================================================="
