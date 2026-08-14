#!/bin/csh -f
if ($#argv < 1 || $#argv > 2) then
  echo "Usage: csh -f scripts/train_balanced_contact_mvp.csh /absolute/path/to/realistic_1k [seed]"
  exit 2
endif
set DATASET="$1"
set SEED=42
if ($#argv == 2) set SEED="$2"
set GLOBAL=runs/generic_boundary_kabsch_v1/global/seed${SEED}/best.pt
set INITIAL=runs/joint_gaussian_contact_v1/seed${SEED}/best.pt
set OUTPUT=runs/balanced_joint_contact_v1/seed${SEED}
set PYTHON=python
if (-x .venv/bin/python) set PYTHON=.venv/bin/python
setenv PYTHONPATH src
setenv PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
if (! -f "$GLOBAL" || ! -f "$INITIAL") then
  echo "ERROR: missing matching global or joint-contact checkpoint for seed $SEED"
  exit 1
endif
mkdir -p "$OUTPUT"
$PYTHON scripts/train_balanced_joint_contact.py \
  --dataset "$DATASET" --manifest data/manifests/external_force_v1.json \
  --config config/generic_boundary_default.json --global-checkpoint "$GLOBAL" \
  --initial-checkpoint "$INITIAL" --output "$OUTPUT" --seed "$SEED" --device cuda \
  --epochs 35 --draws 120 --linear-lr 0.0001 --angular-lr 0.0005 \
  --angular-steps 2 --patience 10
