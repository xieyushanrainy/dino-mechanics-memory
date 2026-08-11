#!/bin/csh -f

# Create a project-local Python environment without Conda.
# Usage: csh -f scripts/create_lab_venv.csh [python3.11 executable]

if ($#argv > 1) then
  echo "Usage: csh -f scripts/create_lab_venv.csh [python3.11 executable]"
  exit 2
endif

if ($#argv == 1) then
  set BASE_PYTHON = "$1"
else
  set BASE_PYTHON = python3.11
endif

if (! -f pyproject.toml || ! -f requirements-lab.txt) then
  echo "ERROR: run this script from the dino-mechanics-memory project root"
  exit 1
endif

which "$BASE_PYTHON" >& /dev/null
if ($status != 0) then
  echo "ERROR: Python 3.11 was not found: $BASE_PYTHON"
  echo "Pass its absolute path, for example:"
  echo "  csh -f scripts/create_lab_venv.csh /usr/bin/python3.11"
  exit 1
endif

if (! -x .venv/bin/python) then
  "$BASE_PYTHON" -m venv .venv
  if ($status != 0) exit 1
endif

.venv/bin/python -m pip install --upgrade pip setuptools wheel
if ($status != 0) exit 1
.venv/bin/python -m pip install \
  torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu126
if ($status != 0) exit 1
.venv/bin/python -m pip install -r requirements-lab.txt
if ($status != 0) exit 1
.venv/bin/python -m pip install -e . --no-deps
if ($status != 0) exit 1

.venv/bin/python -m pytest -q
if ($status != 0) exit 1

echo "Local environment ready: $cwd/.venv"
echo "Use .venv/bin/python directly or run: source .venv/bin/activate.csh"
