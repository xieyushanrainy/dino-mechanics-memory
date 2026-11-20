#!/bin/csh -f

# Rotation ablation, 2x2 factorial, run to convergence on lab GPUs.
#
# The local 8-epoch sweep (runs/probes_rotation_v1) left two questions open,
# and neither can be settled at that length:
#
#   1. The three loss arms traced one trajectory within 0.3 deg at EVERY
#      epoch, so the objective looked inert -- except chordal predicted more
#      rotation than baseline at every single epoch (17.4 vs 15.1 deg at
#      epoch 8, target 54.9). Systematic, small, and possibly still growing.
#   2. The omega residual was the only arm to change behaviour: ~46 deg of
#      predicted rotation against baseline's ~15, but rotated the wrong way,
#      so its geodesic error (66.3) was worse than predicting nothing (54.9).
#      It descended at 0.35 deg/epoch against baseline's 0.70, from a worse
#      start, with magnitude pinned at the zero-init prior.
#
# Confounded at 8 epochs: a slow starter is indistinguishable from a dead end.
# This runs the full 2x2 -- {baseline, chordal} x {absolute, residual} -- so
# the loss factor, the architecture factor, and their interaction separate.
# The residual fixes magnitude and chordal nudges magnitude, so whether they
# compose or collide is the question the combined arm answers.
#
# Convergence, not truncation: --patience stops each arm when validation
# stalls, with --epochs only a ceiling. All four arms share seed, data order,
# model size, optimiser and LR schedule.
if ($#argv > 6) then
  echo "Usage: csh -f experiments/rotation_rigid_prior_twopass_v1/probes/lab/train_rotation_convergence_probe.csh [dataset_root] [arms] [epochs] [patience] [draws] [max_batches]"
  echo "  arms: all | baseline | chordal | omega_residual | chordal_residual (comma-separated)"
  exit 2
endif

set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
set REQUESTED = all
set EPOCHS = 200
set PATIENCE = 20
set DRAWS = 120
# Caps batches per epoch. The train loader draws exactly $DRAWS batches, so
# this only bites when max_batches < draws; its real effect is capping the
# 416-rollout validation walk, which was 84% of a measured epoch. Held at 120
# so every arm is scored on an identical fixed prefix -- a biased subset
# estimate used consistently for ranking and early stopping, not a cohort
# mean. Pass 0 to uncap for unbiased absolute numbers (much slower).
set MAXBATCH = 120

if ($#argv >= 1) set DATASET = "$1"
if ($#argv >= 2) set REQUESTED = "$2"
if ($#argv >= 3) set EPOCHS = "$3"
if ($#argv >= 4) set PATIENCE = "$4"
if ($#argv >= 5) set DRAWS = "$5"
if ($#argv >= 6) set MAXBATCH = "$6"

set ARMS = (baseline chordal omega_residual chordal_residual)
if ("$REQUESTED" != "all") set ARMS = (`echo "$REQUESTED" | tr ',' ' '`)
foreach ARM ($ARMS)
  switch ("$ARM")
    case baseline:
    case chordal:
    case omega_residual:
    case chordal_residual:
      breaksw
    default:
      echo "ERROR: unknown arm: $ARM"
      exit 2
  endsw
end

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

foreach ARM ($ARMS)
  # Loss variant and architecture are independent flags: the residual composes
  # the learned Kabsch rotation onto the integrated observed-omega prior and
  # is orthogonal to which rotation objective scores it.
  set LOSS = baseline
  set RESIDUAL = ""
  switch ("$ARM")
    case chordal:
      set LOSS = chordal
      breaksw
    case omega_residual:
      set RESIDUAL = "--rotation-residual"
      breaksw
    case chordal_residual:
      set LOSS = chordal
      set RESIDUAL = "--rotation-residual"
      breaksw
  endsw

  set OUTPUT = "$RUN/e4_${ARM}/seed${SEED}"
  if (-e "$OUTPUT/best.pt" && ! -e "$OUTPUT/latest.pt") then
    echo "ERROR: best.pt exists without resumable latest.pt: $OUTPUT"
    exit 1
  endif
  if (-e "$OUTPUT/complete.json") then
    echo "SKIP ${ARM}: already complete at $OUTPUT"
    continue
  endif
  mkdir -p "$OUTPUT"

  echo "=== $ARM start `date` (loss=$LOSS residual='$RESIDUAL' epochs=$EPOCHS patience=$PATIENCE) ==="
  $PYTHON -m $PROBE \
    --dataset "$DATASET" --manifest "$MANIFEST" --config "$CONFIG" \
    --arm "$LOSS" --output "$OUTPUT" --seed "$SEED" --device cuda \
    --epochs "$EPOCHS" --patience "$PATIENCE" --draws "$DRAWS" \
    --lr 0.0002 --accumulation 4 --max-batches "$MAXBATCH" $RESIDUAL
  if ($status != 0) then
    echo "ERROR: $ARM failed"
    exit 1
  endif
  echo "=== $ARM done `date` ==="
end

echo ""
echo "All arms done. Histories: $RUN/e4_<arm>/seed${SEED}/history.json"
echo "Rank on validation_metrics.rotation_geodesic_degrees (identity hedge = 54.93 deg)."
echo "Loss totals compare only within a loss family: baseline vs omega_residual,"
echo "and chordal vs chordal_residual. Never baseline vs chordal."
$PYTHON scripts/summarise_rotation_probe.py --run "$RUN" --seed "$SEED"
exit 0
