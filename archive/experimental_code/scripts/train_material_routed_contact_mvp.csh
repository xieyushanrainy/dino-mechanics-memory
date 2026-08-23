#!/bin/csh -f

# Resumable MVP: frozen trunk + frozen rigid expert, then soft expert and gate.
if ($#argv > 1) then
  echo "Usage: csh -f scripts/train_material_routed_contact_mvp.csh [dataset_root]"
  exit 2
endif
set DATASET = "/cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets"
if ($#argv == 1) set DATASET = "$1"
set MANIFEST = data/manifests/rigid_multiboundary_v2.json
set COHORT = data/manifests/deformation_pure_cohorts_v1_candidate.json
set CONFIG = config/rigid_multiboundary_v2.json
set GLOBAL = runs/official_rigid_multiboundary_v2/global/seed42/best.pt
set RIGID = runs/official_rigid_multiboundary_v2_unified_se3_contact_v3_staged/linear/seed42/best.pt
set RUN = runs/material_routed_contact_mvp_v1
set SOFT = "$RUN/soft_expert/seed42"
set GATE = "$RUN/material_gate/seed42"
set PYTHON = python
if (-x .venv/bin/python) set PYTHON = .venv/bin/python

foreach ROOT (realistic_1k realistic_1k_cube_colliders v4_resimulation_runs_150_packaged v4_resimulation_runs_150_floor_only_packaged)
  if (! -d "$DATASET/$ROOT") then
    echo "ERROR: required dataset root missing: $DATASET/$ROOT"
    exit 1
  endif
end
foreach FILE ($MANIFEST $COHORT $CONFIG $GLOBAL $RIGID)
  if (! -f "$FILE") then
    echo "ERROR: required frozen input missing: $FILE"
    exit 1
  endif
end
setenv PYTHONPATH src:scripts
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
mkdir -p "$SOFT" "$GATE"

if (! -e "$SOFT/complete.json") then
  if (-e "$SOFT/best.pt" && ! -e "$SOFT/latest.pt") then
    echo "ERROR: unsafe soft-expert resume state"
    exit 1
  endif
  $PYTHON scripts/train_soft_rebound_expert_mvp.py --dataset "$DATASET" --manifest "$MANIFEST" \
    --config "$CONFIG" --global-checkpoint "$GLOBAL" --rigid-checkpoint "$RIGID" \
    --output "$SOFT" --seed 42 --device cuda
  if ($status != 0) exit 1
endif

if (! -e "$GATE/metrics.json") then
  $PYTHON scripts/train_causal_material_gate_mvp.py --dataset "$DATASET" --manifest "$MANIFEST" \
    --cohort-manifest "$COHORT" --config "$CONFIG" --global-checkpoint "$GLOBAL" \
    --rigid-checkpoint "$RIGID" --soft-checkpoint "$SOFT/best.pt" --output "$GATE" \
    --cache "$GATE/features.pt" --seed 42 --device cuda
  if ($status != 0) exit 1
endif

$PYTHON scripts/evaluate_material_routed_contact_mvp.py --dataset "$DATASET" --manifest "$MANIFEST" \
  --cohort-manifest "$COHORT" --config "$CONFIG" --global-checkpoint "$GLOBAL" \
  --rigid-checkpoint "$RIGID" --soft-checkpoint "$SOFT/best.pt" \
  --gate-checkpoint "$GATE/best.pt" --gate-metrics "$GATE/metrics.json" \
  --output "$RUN/validation.json" --device cuda
