# DINO Mechanics Memory

DINO Mechanics Memory is the standalone implementation of the selected
Memory-first causal deformation architecture. DINO retrieves training objects;
their compact mechanical memories provide the complete deformation prediction.
There is no deformation base before retrieval and no ground-truth query contact,
stage, or event-time conditioning at inference.

The supported training pipeline contains exactly three stages:

1. shared global physics: ballistic-plus-residual COM and rotation share one
   random-initialized physical trunk;
2. causal interaction: predict pointwise interaction features, contact, and
   event-relative time from the rigid reference trajectory;
3. Memory-first deformation: retrieve the top three training objects and jointly
   train the interaction query, compact source encoder, and memory reader.

See [the architecture specification](docs/MEMORY_FIRST_ARCHITECTURE.md) for the
complete model and causal contract. Removed research branches and their measured
failure reasons are recorded in [failed experiments](docs/FAILED_EXPERIMENTS.md).

## Repository layout

```text
src/dino_mechanics_memory/  complete model, physics, geometry, data and training code
config/                     fixed model and memory configurations
data/manifests/             frozen UID split manifest
scripts/train_all.csh       three-stage, three-seed CUDA launcher
tests/                      architecture and causal-contract tests
```

The graph operations, canonical geometry, trajectory loader, physical backbone,
and global losses are ordinary internal modules of the main package. The project
does not import code from the old POC repository, and no V4 checkpoint weights
are used.

## Environment setup

### Lab machine without Conda

The primary lab setup is a Python 3.11 virtual environment stored inside the
project as `.venv/`. From the project root:

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
csh -f scripts/create_lab_venv.csh
```

The setup script creates `.venv`, installs the CUDA 12.6 PyTorch wheels and all
project/test dependencies, installs this package in editable mode, and runs the
test suite. It requires a system Python 3.11 installation but does not require
Conda. If `python3.11` is not on `PATH`, pass its absolute location:

```csh
csh -f scripts/create_lab_venv.csh /absolute/path/to/python3.11
```

The training launchers automatically use `.venv/bin/python`; activation is not
required. For an interactive shell, activation is optional:

```csh
source .venv/bin/activate.csh
```

Check CUDA before starting a full run:

```csh
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
```

Expected output includes `True` and CUDA `12.6`.

### Optional Conda setup

Where Conda is available:

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
conda env create -f environment.yml
conda activate dino-mechanics-memory
python -m pip install -e .
python -m pytest -q
```

If the Conda environment already exists:

```csh
conda activate dino-mechanics-memory
conda env update -f environment.yml --prune
python -m pip install -e .
```

## Dataset

Training currently expects the frozen trajectory dataset schema described by the
included manifest. The dataset itself is intentionally not duplicated in this
repository. Supply its absolute directory to the launcher. The directory must
contain the trajectory files and subset metadata expected by the dataset loader.

For the existing lab copy, this is normally:

```text
/cs/student/project_msc/2025/cgvi/yushaxie/mpm-dino-poc/v41/dataset
```

The code and environment are standalone; using that path only reuses the large
dataset files. The model does not import the old repository.

The frozen split has two deliberately distinct integrity identifiers:

```text
canonical manifest content SHA-256:
2f4add1aa6f6f68b965d031cf12bf60f981a10f628a09bdc7f75a574cd42949b

physical data/manifests/uid_splits.json file SHA-256:
ae610c7a2f38c8db6fa07fcdf535167eacf2a759767dd63ae893df0d3589214e
```

The loader verifies both. The canonical hash identifies the split content stored
inside the JSON; the file hash also fixes its exact serialization.

## Run all training stages

The launcher requires an otherwise free GPU with at least approximately 12 GiB
available for the most demanding Memory-first stage.

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
mkdir -p runs/memory_first

nohup csh -f scripts/train_all.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/mpm-dino-poc/v41/dataset \
  >& runs/memory_first/console.log &

echo $! >! runs/memory_first/launcher.pid
```

Monitor it with:

```csh
tail -f runs/memory_first/console.log
```

Outputs are written to:

```text
runs/memory_first/global/seed*/best.pt
runs/memory_first/interaction/seed*/best.pt
runs/memory_first/bank/training_bank.pt
runs/memory_first/deformation/seed*/best.pt
```

Each downstream stage requires the matching-seed checkpoint from the preceding
stage. The shared physical model is frozen during Memory-first deformation
training; the interaction encoder is jointly fine-tuned with memory.

## Individual commands

After editable installation, inspect the supported interface with:

```csh
dmm --help
dmm train --help
```

Only `shared-global`, `shared-interaction`, and `shared-memory-first` are exposed.

## Selected external-force cohort

The separately frozen `realistic_1k` rigid/soft-solid cohort is described in
[`docs/NEW_DATASET_COMPATIBILITY.md`](docs/NEW_DATASET_COMPATIBILITY.md). Its
three-seed launcher is:

```csh
csh -f scripts/train_external_force.csh /absolute/path/to/realistic_1k
```

This path adapts data to the unchanged V5 model. It does not add force or
family/material inputs. The retained fast rotation adaptation is the
weighted-Kabsch experiment documented in
[`docs/NEW_DATASET_COMPATIBILITY.md`](docs/NEW_DATASET_COMPATIBILITY.md).

The generic variable-plane boundary pipeline is documented in
[`docs/FLOOR_BOUNDARY_GRAPH_EXPERIMENT.md`](docs/FLOOR_BOUNDARY_GRAPH_EXPERIMENT.md)
and launched with:

```csh
csh -f scripts/train_generic_boundaries.csh /absolute/path/to/realistic_1k
```

## Gaussian contact-corrector MVP

The post-contact credibility experiment freezes the matching generic-boundary
global checkpoint and trains only a small recurrent COM/velocity corrector.
Weighted-Kabsch rotation remains frozen. A Gaussian point-to-plane activation
localises learned corrections, and deterministic plane projection prevents a
rigid proposal from remaining behind a valid boundary. Checkpoint selection is
rigid-only; the generated report separately audits rigid and soft-inclusive
validation trajectories. The sealed test split is never loaded.

Run both seeds sequentially with:

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
mkdir -p runs/gaussian_contact_corrector_v1

nohup csh -f scripts/train_contact_corrector_mvp.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/gaussian_contact_corrector_v1/console.log &

echo $! >! runs/gaussian_contact_corrector_v1/launcher.pid
tail -f runs/gaussian_contact_corrector_v1/console.log
```

This expects matching frozen baselines at:

```text
runs/generic_boundary_kabsch_v1/global/seed42/best.pt
runs/generic_boundary_kabsch_v1/global/seed123/best.pt
```

Each output directory contains `best.pt`, `history.json`, and
`credibility_metrics.json`. The latter compares penetration, false floating,
and false rebound rates against the uncorrected global checkpoint.
