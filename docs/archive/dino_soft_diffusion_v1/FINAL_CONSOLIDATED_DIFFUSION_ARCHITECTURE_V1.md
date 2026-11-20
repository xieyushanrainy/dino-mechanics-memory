# Final consolidated mixed rigid/soft diffusion architecture (E16g)

> **Rejected consolidation.** E16g passed aggregate parity gates, but matched visual review found substantially reduced soft rebound and visible floating/contact degradation. E15d remains the selected mixed rigid/soft diffusion model.

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan, run, validate, and document
- Origin Date: 2026-10-22
- Verification Status: VERIFIED on the 208-episode UID-disjoint validation split
- Version Label: E16g

## Selected checkpoint

`runs/dino_soft_diffusion_v1/E16g_consolidated_final.pt`

SHA-256:
`882b581201610b0cd7ef9da70e19911b9432a326e5d6d0d85a04cf13b19b7661`

The 11.76 MiB checkpoint contains 3,060,968 parameters and every learned layer
after the non-generative GNN trunk.  Its only upstream learned dependency is:

`runs/plan_v3/seed_armA.pt`

It does not load B4, E1b, E8a, E10a2, E10e, E13a, E15c, or E15d.  Those names
do not occur in its 218 model-state keys.  It uses no oracle future at
inference, no material label input, and no deterministic pose projection.

## Inputs and outputs

### Observation inputs

- 128-D `physical_hidden` feature from the frozen non-generative GNN trunk;
- 768-D global DINO feature;
- 128 canonical surface points and their 384-D pointwise DINO features;
- up to six observation-relative boundary-plane tokens, each containing plane
  normal, normalized COM offset, and observed surface gap; and
- the observed COM/rotation and object radius used by the trajectory chart.

The validation data used here is floor-only.  The masked plane-set interface is
compatible with multiple planes, but multi-plane generalization is not claimed
by E16g without matched training/validation evidence.

### Diffusion state

At every reverse step, one temporal network maps a noisy 59-frame, 49-channel
state directly to the estimated clean state:

| Channels | Meaning |
|---:|---|
| 6 | rigid path: incremental rotation and boundary-relative COM chart |
| 7 | contact active value, canonical contact anchor, local contact normal |
| 24 | compact deformation trajectory latent |
| 12 | contact-patch covariance, pressure centre, and normal impulse |

### Decoded outputs

- COM trajectory and rotation trajectory;
- per-frame contact probability and pointwise contact/pressure distribution;
- per-point deformation trajectory; and
- patch covariance, pressure centre, impulse, and derived wrench.

## Architecture

```text
observed RGB / point cloud / boundary planes
       │
       ├── frozen non-generative GNN trunk ──► 128-D physical feature
       ├── DINO ─────────────────────────────► global + pointwise appearance
       └── plane tokenization ───────────────► masked unordered plane set
                                                    │
noisy 59 x 49 joint physics state + diffusion step  │
       │                                            │
       └──────────────► direct temporal denoiser ◄──┘
                              │
          ┌───────────────────┼──────────────────────┐
          ▼                   ▼                      ▼
     path (6)          contact (7)        deformation latent (24)
          │                   │                      │
          │                   └──────────┐           ▼
          │                              │   contact-centred point decoder
          ▼                              ▼           │
 boundary-relative              patch/wrench (12)   ▼
 chart conversion                       │     per-point deformation
          │                              ▼
          ▼                    dynamic point-pressure decoder
     COM + rotation                      │
          │                              ▼
          └──────────────► same-step mechanics feedback
                                      │
                                      └──► next reverse-diffusion state
```

The boundary-relative chart and point-field decoder perform deterministic
conversions from generated variables to physical coordinates.  They do not
project, correct, or optimize a sampled pose after inference.

## One-command training schedule

E16g was trained from random post-trunk initialization in one invocation:

```bash
PYTHONPATH=src:. python -m experiments.dino_soft_diffusion_v1.train_consolidated \
  --device mps \
  --codec-steps 3000 \
  --diffusion-steps 2125 \
  --check-every 500 \
  --audit-every 0 \
  --rollin-start 2000 \
  --rollin-batch 2 \
  --rollin-check-every 25 \
  --contact-weight .5 \
  --area-weight .5 \
  --rigid-weight 25 \
  --path-emphasis-start 2100 \
  --path-emphasis-weight 1.5 \
  --path-emphasis-lr 2e-5 \
  --batch 8 \
  --output runs/dino_soft_diffusion_v1/E16g_single_run_final.json
```

The phases are part of one training job and one model:

1. train the embedded deformation codec, then freeze it;
2. train the complete joint denoiser with random diffusion steps;
3. train 100 updates from states produced by 27 reverse steps, differentiating
   through the final three steps; and
4. reset the optimizer and run 25 lower-rate path-emphasis updates.

## Matched validation result

The audit uses one ordinary unguided 30-step reverse sample for each of all 208
validation episodes.

| Metric | E15d step 50 | E16g | E16 gate |
|---|---:|---:|---:|
| Patch-area ratio | **2.9457** | 3.2222 | <= 3.25 |
| Pressure-centre error / radius | 0.5686 | **0.4827** | <= 0.63 |
| COM RMSE / radius | **0.5355** | 0.5510 | <= 0.59 |
| Rotation error | 54.67 deg | **50.46 deg** | <= 60 deg |
| Contact F1 | 0.9299 | **0.9319** | >= 0.91 |
| Soft deformation direction | 0.0619 | **0.0765** | >= 0.055 |
| Rigid leakage / radius | 0.001351 | **0.000368** | <= 0.0015 |

E16g passes every predeclared parity gate.  Relative to E15d, it improves
pressure localization, rotation, contact F1, soft deformation direction, and
rigid leakage.  COM and patch area are modestly worse but remain inside the
accepted envelope.

## Inference and audit

Matched validation audit:

```bash
PYTHONPATH=src:. python -m experiments.dino_soft_diffusion_v1.evaluate_consolidated \
  --device mps \
  --checkpoint runs/dino_soft_diffusion_v1/E16g_consolidated_final.pt \
  --output runs/dino_soft_diffusion_v1/E16g_consolidated_final_audit.json
```

The sealed test set remains untouched.  The next legitimate action is to lock
this checkpoint and run the existing sealed-test protocol once, if and when a
final test evaluation is explicitly authorized.
