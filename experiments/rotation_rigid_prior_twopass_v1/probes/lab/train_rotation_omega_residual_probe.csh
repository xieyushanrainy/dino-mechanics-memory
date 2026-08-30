#!/bin/csh -f

# E4 architecture arm at full length on lab GPUs.
#
# The local 8-epoch sweep (runs/probes_rotation_v1) showed the three loss arms
# -- baseline, soft_quarter, chordal -- tracing one trajectory within 0.3 deg
# at every epoch, so the objective is not the active variable. The omega
# residual is the only arm that changed behaviour: it predicts ~46 deg of
# rotation against a 54.9 deg target where baseline predicts ~15 deg, but its
# direction is wrong, so its geodesic error (66.3) is worse than baseline
# (49.9) and worse than predicting no rotation at all (54.9).
#
# Open question this run answers: does the residual's direction accuracy
# improve with length. At 8 epochs it descended 0.35 deg/epoch against
# baseline's 0.70, from a worse start, with predicted magnitude pinned at the
# zero-init prior. Either it turns over and passes baseline, or the prior is
# the wrong parameterisation. Run the baseline arm too -- the comparison is
# only meaningful at matched epochs.
if ($#argv > 4) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/train_rotation_omega_residual_probe.csh [dataset_root] [omega_residual|baseline|both] [epochs] [max_batches]"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set REQUESTED = omega_residual
set EPOCHS = 60
# Caps batches per epoch. Note this caps the TRAIN loader as well as the
# validation loader, so it sets epoch size, not just eval cost. Kept at 120 to
# match the local 8-epoch sweep exactly, which makes lab numbers directly
# comparable to it; the absolute value is then a biased subset estimate rather
# than a cohort mean. Pass 0 to uncap both (all 416 rollouts, much slower).
set MAXBATCH = 120
if ($#argv >= 1) set DATASET = "$1"
if ($#argv >= 2) set REQUESTED = "$2"
if ($#argv >= 3) set EPOCHS = "$3"
if ($#argv >= 4) set MAXBATCH = "$4"

if ("$REQUESTED" != "omega_residual" && "$REQUESTED" != "baseline" && "$REQUESTED" != "both") then
  echo "ERROR: arm must be omega_residual, baseline or both"
  exit 2
endif

set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set CONFIG = config/rigid_multiboundary_v2.json
set RUN = runs/probes_rotation_v1_lab
set SEED = 42
set PROBE = experiments.rotation_rigid_prior_twopass_v1.probes.e4_truncated_ablation
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach INPUT ("$MANIFEST" "$CONFIG")
  if (! -f "$INPUT") then
    echo "ERROR: required input missing: $INPUT"
    exit 1
  endif
end
foreach ROOT (realistic_1k realistic_1k_cube_colliders v4_resimulation_runs_150_floor_only_packaged v4_resimulation_runs_150_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end

setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"

$PYTHON -m dino_mechanics_memory.cli audit "$MANIFEST"
if ($status != 0) exit 1

set ARMS = ($REQUESTED)
if ("$REQUESTED" == "both") set ARMS = (omega_residual baseline)

foreach ARM ($ARMS)
  set OUTPUT = "$RUN/e4_${ARM}/seed${SEED}"
  # The probe passes patience=epochs, so it never early-stops; a rerun with a
  # larger --epochs resumes from latest.pt and extends rather than restarting.
  if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
    echo "ERROR: best.pt exists without resumable latest.pt: $OUTPUT"
    exit 1
  endif
  if (-e "$OUTPUT/complete.json") then
    echo "SKIP ${ARM}: already complete at $OUTPUT"
    continue
  endif
  mkdir -p "$OUTPUT"

  # omega_residual is the baseline loss plus --rotation-residual, so the two
  # arms differ only in architecture and their validation totals compare
  # directly. Rank on validation_metrics.rotation_geodesic_degrees regardless.
  set RESIDUAL = ""
  if ("$ARM" == "omega_residual") set RESIDUAL = "--rotation-residual"

  echo "=== $ARM start `date` (epochs $EPOCHS, max_batches $MAXBATCH) ==="
  $PYTHON -m $PROBE \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --arm baseline --output "$OUTPUT" --seed "$SEED" --device cuda \
    --epochs "$EPOCHS" --draws 120 --lr 0.0002 --accumulation 4 \
    --max-batches "$MAXBATCH" $RESIDUAL
  if ($status != 0) then
    echo "ERROR: $ARM failed"
    exit 1
  endif
  echo "=== $ARM done `date` ==="
end

echo "Probe complete. Arm histories under $RUN/e4_<arm>/seed${SEED}/history.json"
echo "Rank on validation_metrics.rotation_geodesic_degrees, not on the loss total."
exit 0
