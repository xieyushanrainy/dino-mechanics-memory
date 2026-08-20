# DINO Mechanics Memory

DINO Mechanics Memory is the standalone implementation of the selected causal
rigid-motion and Memory-first deformation architecture. The only supported
rigid-motion training path is:

1. a random-initialized shared physical trunk predicting ballistic-plus-residual
   COM and integrated weighted-Kabsch rotation;
2. a frozen-global Gaussian linear contact corrector;
3. a frozen-global, frozen-linear contact-gated SO(3) angular corrector.

The linear and angular correctors are deliberately separate. Removed joint,
balanced-joint, prospective-contact, and floor-penalty branches are retained
only as historical results in
[`docs/FAILED_EXPERIMENTS.md`](docs/FAILED_EXPERIMENTS.md).

The deferred deformation path remains causal interaction followed by a mixed
training-only mechanical bank and Memory-first reader. It is not part of the
current official rigid-path run, and it is not yet connected to the corrected
linear-plus-angular rigid trajectory. See
[`docs/OFFICIAL_RIGID_PATH_HANDOVER.md`](docs/OFFICIAL_RIGID_PATH_HANDOVER.md)
for the exact contract and retained deformation strategy.

## Repository layout

```text
src/dino_mechanics_memory/       selected model, data, physics and training code
config/generic_boundary_*.json  selected global and memory configurations
data/manifests/                  frozen dataset splits
scripts/train_official_rigid_path.csh
tests/                           architecture and causal-contract tests
```

The package is standalone and does not import source code from the earlier
`mpm-DINO-poc` repository. Existing run directories are research evidence, not
alternative executable architecture paths.

## Environment setup

On the lab machine, create a Python 3.11 virtual environment inside the project:

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
csh -f scripts/create_lab_venv.csh
```

The script creates `.venv`, installs CUDA PyTorch and the project in editable
mode, and runs the tests. If `python3.11` is not on `PATH`, pass its absolute
path as the second command's final argument. Activation is optional because the
training launcher selects `.venv/bin/python` automatically.

Verify CUDA with:

```csh
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
```

Where Conda is available, `environment.yml` remains an equivalent environment
definition:

```csh
conda env create -f environment.yml
conda activate dino-mechanics-memory
python -m pip install -e .
python -m pytest -q
```

## Dataset contract

The official rigid-path run uses:

```text
new_datasets/realistic_1k
data/manifests/external_force_v1.json
```

The frozen cohort contains 120 training UIDs, 15 validation UIDs, and 12 sealed
test UIDs. Every selected UID contributes eight impulse rollouts. Training is
balanced at 80 soft-inclusive and 40 rigid training UIDs; family and material
labels are sampling/reporting metadata only and are never model inputs. The
sealed test trajectories must not be loaded during training, validation,
debugging, or checkpoint selection.

The adapter uses frames 0 and 1 as observations and predicts frames 2--60. It
does not provide force metadata as an explicit model input. Dataset details and
selection evidence are recorded in
[`docs/NEW_DATASET_COMPATIBILITY.md`](docs/NEW_DATASET_COMPATIBILITY.md).

## Official two-seed rigid-path training

Run seeds 42 and 123 sequentially; each seed completes all three stages before
the next starts:

```csh
cd /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory
mkdir -p runs/official_rigid_path_v1

nohup csh -f scripts/train_official_rigid_path.csh \
  /cs/student/project_msc/2025/cgvi/yushaxie/dino-mechanics-memory/new_datasets/realistic_1k \
  >& runs/official_rigid_path_v1/console.log &

echo $! >! runs/official_rigid_path_v1/launcher.pid
tail -f runs/official_rigid_path_v1/console.log
```

The run trains until validation plateau, with safety ceilings of 300 epochs for
global motion and 150 epochs for each contact corrector. Outputs are:

```text
runs/official_rigid_path_v1/global/seed*/best.pt
runs/official_rigid_path_v1/linear_contact/seed*/best.pt
runs/official_rigid_path_v1/angular_contact/seed*/best.pt
runs/official_rigid_path_v1/stage_timings.tsv
```

Each history row records epoch and cumulative elapsed time. The consolidated
timing file records every training and evaluation stage.

## Deferred deformation contract

The retained deformation design has no pre-memory deformation base. Mean
valid-point DINO selects the top three source UIDs, but DINO is not passed to
the mechanical source encoder. Training retrieval is leave-one-UID-out and all
sources come from the frozen training split. The source encoder compresses each
phase into mechanical tokens, predicted event-relative time interpolates those
tokens, and the post-retrieval reader predicts the complete canonical
deformation using query-only subtraction:

```text
tanh(decoder(query, attended_memory) - decoder(query, zero_memory))
```

Consequently, zero memory produces exactly zero deformation. Ground-truth
query contact, event time, future trajectory, deformation, family, and material
labels are prohibited inference inputs. Interaction and Memory-first training
now consume the selected global-plus-linear-plus-angular trajectory through a
frozen, hash-verified `SelectedRigidPath`; no official deformation run has yet
used this interface.

## Supported interfaces

The main CLI retains the causal research stages `shared-global`,
`shared-interaction`, and `shared-memory-first`; the latter two implement the
deferred deformation strategy. The official executable training entry point is
`scripts/train_official_rigid_path.csh`. Linear and angular component scripts
remain because that launcher invokes them directly.

Run the contract suite with:

```csh
.venv/bin/python -m pytest -q
```
