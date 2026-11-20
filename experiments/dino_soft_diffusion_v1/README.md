# E15d mixed rigid/soft diffusion

This package contains the selected E15d pressure/wrench diffusion model and the
shared modules needed to reproduce it. Historical standalone experiments have
been moved to `../../archive/experimental_code/dino_soft_diffusion_v1/`; their
documents and the original chronology are under
`../../docs/archive/dino_soft_diffusion_v1/`.

## Selected artifact

```text
runs/dino_soft_diffusion_v1/E15d_generated_rollin_best.pt
```

- validation: 208 UID-disjoint episodes;
- inference oracle: none;
- material label input: none;
- pose projection or post-hoc contact correction: none;
- sealed test split: untouched.

## Data flow

```text
first two observations + point cloud + DINO + floor plane
             │
             ▼
   frozen C1/B4 + E1b path prior
             │
             ▼
joint temporal diffusion state
  ├── COM + rotation path
  ├── contact activation/anchor/normal
  ├── deformation latent
  └── contact-patch/wrench seed
             │
             ▼
nonnegative point-pressure field
             │
             ├── pressure centre and spread
             └── impulse and contact torque
             │
             ▼
same-step mechanics feedback + E10a2 graph deformation decoder
             │
             ▼
sampled COM, rotation, contact and per-point deformation
```

## Active implementation

- `train_patch_wrench_generation.py`: E15 training, generated-state roll-in
  and matched validation audit.
- `patch_wrench_generation.py`: joint denoiser, point-pressure decoder and
  same-step geometry/wrench feedback.
- `model.py`: protected DINO-conditioned path prior and C1 loader.
- `contact_model.py`, `graph_model.py`: contact-rooted deformation codec and
  multiscale point-graph refiner.
- `train_coupled_generation.py`, `train_contact_latent_diffusion.py`,
  `train_joint.py`, `train_path.py`: shared preparation, decoding and loss
  functions required by E15d.
- `prepare_mixed_cache.py`: frozen mixed rigid/soft cache preparation.
- `audit_e15_inverse_wrench.py`: pressure/wrench target feasibility audit.

## Reproduction

The checkpoint is modular and requires its frozen upstream artifacts:

```text
runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt
runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt
runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt
runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt
runs/dino_soft_diffusion_v1/E10e_self_contact_graph_diffusion_best.pt
runs/dino_soft_diffusion_v1/E13a_dissipative_generation_best.pt
```

The exact command-line defaults and checkpoint schema are in
`train_patch_wrench_generation.py`. The selected architecture, metrics and
limitations are documented in
[`../../docs/FINAL_DIFFUSION_ARCHITECTURE_V1.md`](../../docs/FINAL_DIFFUSION_ARCHITECTURE_V1.md).

## Rejected consolidation

E16g attempted to train one direct post-trunk checkpoint. It passed the
predeclared aggregate metric gates, but a matched GT/E15d/E16g render audit
showed clear loss of soft bounce plus floating/contact degradation. E16g is
therefore archived and must not be presented as the selected model.
