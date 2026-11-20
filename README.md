# DINO Mechanics Memory

DINO Mechanics Memory predicts the future 3D motion and deformation of an
object from its first two observed frames. The task is multimodal: the same
sparse observation can lead to different rotations, contact events, resting
faces and deformation patterns.

The repository contains a deterministic regression model and a generative
diffusion model:

| Approach | Prediction | Visualisation |
|---|---|---|
| **Regression** | One material-conditioned rigid/soft future | [PhysTrace regression gallery](https://phystrace.pages.dev/) |
| **Diffusion — E15d** | Multiple rigid/soft futures with learned contact mechanics | [Rigid diffusion gallery](https://phystrace-c1-rigid.xieyushanrainy.chatgpt.site/) |

## Architecture

```mermaid
flowchart LR
    O[First two observations] --> V[DINO appearance features]
    O --> P[Object point cloud and boundary planes]
    V --> G[Boundary-aware GNN trunk]
    P --> G

    G --> R{Regression route}
    R --> M[Material router]
    M --> RR[Rigid path correction]
    M --> RS[Soft deformation memory]
    RR --> RO[One COM, rotation and deformation future]
    RS --> RO

    G --> D{Diffusion route: E15d}
    V --> D
    P --> D
    D --> J[Joint denoiser: path, contact, deformation and wrench]
    J --> Q[Surface-pressure and mechanics feedback]
    Q --> S[Sampled COM, rotation and per-point deformation futures]
```

## Example rollouts

Each clip compares the recorded ground-truth trajectory on the left with the
model prediction on the right. Click a preview to inspect the case in the
interactive gallery.

### Rigid diffusion — floor contact

[![Ground truth and C1 diffusion floor rollout](docs/media/rollout_comparisons/rigid_floor_3ab23db8_r1.gif)](https://phystrace-c1-rigid.xieyushanrainy.chatgpt.site/?uid=3ab23db82b9b42e7af8fc1818c01b885&boundary=floor&view=mesh&rollout=1)

[MP4 comparison](docs/media/rollout_comparisons/rigid_floor_3ab23db8_r1.mp4) ·
[Interactive viewer](https://phystrace-c1-rigid.xieyushanrainy.chatgpt.site/?uid=3ab23db82b9b42e7af8fc1818c01b885&boundary=floor&view=mesh&rollout=1)

### Rigid diffusion — box contact

[![Ground truth and C1 diffusion box rollout](docs/media/rollout_comparisons/rigid_box_2517de83_r2.gif)](https://phystrace-c1-rigid.xieyushanrainy.chatgpt.site/?uid=2517de834ad7418ea367ecdacd13524c&boundary=box&view=mesh&rollout=2)

[MP4 comparison](docs/media/rollout_comparisons/rigid_box_2517de83_r2.mp4) ·
[Interactive viewer](https://phystrace-c1-rigid.xieyushanrainy.chatgpt.site/?uid=2517de834ad7418ea367ecdacd13524c&boundary=box&view=mesh&rollout=2)

### Soft regression — floor contact

[![Ground truth and soft regression floor rollout](docs/media/rollout_comparisons/soft_floor_85979776_r0.gif)](https://phystrace.pages.dev/?uid=85979776d460417ea0db90a10a38122b&boundary=floor&view=mesh&rollout=0)

[MP4 comparison](docs/media/rollout_comparisons/soft_floor_85979776_r0.mp4) ·
[Interactive viewer](https://phystrace.pages.dev/?uid=85979776d460417ea0db90a10a38122b&boundary=floor&view=mesh&rollout=0)

### Regression approach

The regression model encodes observed geometry, appearance and boundary
relations with a shared GNN trunk. A DINO-conditioned material router then
selects the appropriate motion path:

1. the rigid branch refines the trunk's COM and rotation trajectory around
   contact and settling;
2. the soft branch uses a causal multi-bounce memory representation to predict
   material-dependent deformation and restoration; and
3. the two branches produce one complete future trajectory for the object.

Architecture and implementation:

- [regression architecture](docs/MATERIAL_ROUTED_MEMORY_FIRST_ARCHITECTURE_V4.md);
- [material router and rigid path](src/dino_mechanics_memory/material_routed_contact.py);
- [memory-based deformation module](src/dino_mechanics_memory/memory.py);
- [training stages and losses](src/dino_mechanics_memory/training.py);
- [selected training launcher](scripts/train_material_routed_deformation_multibounce_v4.csh).

Selected checkpoint:

```text
runs/material_routed_deformation_directional_mvp_v4_multibounce/seed42/best.pt
```

### Diffusion approach — E15d

E15d models the range of plausible futures. It combines the boundary-aware
C1/B4 rigid path foundation with the DINO-conditioned E1b path prior, then
jointly denoises four synchronized sequences:

1. COM translation and object rotation;
2. contact activation, contact position and contact normal;
3. a compact deformation trajectory; and
4. contact-patch shape, pressure and impulse.

At each denoising step, the predicted pose transforms the canonical object
surface. A learned surface-pressure decoder estimates how contact force is
distributed across those points. The resulting contact centre, spread,
impulse and torque feed back into the path, while a multiscale point graph
decodes the final per-point deformation. Repeated sampling produces different
physically plausible motion and resting-pose candidates.

Architecture and implementation:

- [selected E15d architecture](docs/FINAL_DIFFUSION_ARCHITECTURE_V1.md);
- [E15 experiment and validation record](docs/DINO_SOFT_DIFFUSION_E15_DYNAMIC_PRESSURE.md);
- [active diffusion package](experiments/dino_soft_diffusion_v1/README.md);
- [joint diffusion training and evaluation](experiments/dino_soft_diffusion_v1/train_patch_wrench_generation.py);
- [pressure decoder and mechanics feedback](experiments/dino_soft_diffusion_v1/patch_wrench_generation.py);
- [contact and deformation graph](experiments/dino_soft_diffusion_v1/graph_model.py).

Selected checkpoint:

```text
runs/dino_soft_diffusion_v1/E15d_generated_rollin_best.pt
```

The current E15d mixed rigid/soft model is trained on floor interactions. The
rigid C1/B4 model additionally covers floor and box scenes, as shown in the
rigid diffusion gallery.

## Dataset and visualisation

The dataset and original visualisation script used by this project were
provided by our collaborator [Robert Wang](https://github.com/wangzican).
Dataset files are kept outside version control and must not be committed to
this repository. Please reach out to Robert if you need access to the data.

Dataset structure, exclusions and split rules are described in the
[dataset contract](docs/RIGID_MULTIBOUNDARY_DATASET_V2.md). The local rollout
viewer and rendering workflow are documented in
[visualisation/LOCAL_ROLLOUT_VIEWER.md](visualisation/LOCAL_ROLLOUT_VIEWER.md).

## Repository map

- [`src/dino_mechanics_memory/`](src/dino_mechanics_memory/): shared model,
  geometry, losses and data utilities.
- [`experiments/dino_soft_diffusion_v1/`](experiments/dino_soft_diffusion_v1/):
  selected E15d diffusion implementation.
- [`scripts/`](scripts/): regression training, evaluation and rendering entry
  points.
- [`visualisation/`](visualisation/): local rollout viewer and website.
- [`docs/README.md`](docs/README.md): documentation entry point.
- [`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md): selected results and
  experiment history.
- [`archive/experimental_code/`](archive/experimental_code/): archived
  research code.

## Environment and verification

```bash
csh -f scripts/create_lab_venv.csh
export PYTHONPATH=src:scripts:.
python -m pytest -q
```
