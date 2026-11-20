# Selected diffusion architecture: E15d pressure/wrench model

> **Current mixed rigid/soft diffusion winner.** E16g is rejected: its simpler
> direct architecture passed aggregate gates but lost the visibly important
> soft rebound and contact behaviour retained by E15d.

**Status:** selected mixed rigid/soft diffusion architecture
**Balanced checkpoint:** `runs/dino_soft_diffusion_v1/E15d_generated_rollin_best.pt`  
**Path/wrench checkpoint:** `runs/dino_soft_diffusion_v1/E15d_generated_rollin_step100.pt`  
**Validation:** 208 UID-disjoint validation episodes; sealed test untouched  
**Inference oracle:** none  
**Pose projection:** none

## Scope and selection status

E15d step 50 is the selected balanced mixed rigid/soft diffusion model. It
retains the floor-calibrated C1/E1b path prior, jointly generates path, contact,
deformation and wrench, and feeds a learned point-pressure field back into the
trajectory during denoising. Selection is based on the quantitative validation
audit together with matched visual comparison against the attempted E16g
consolidation.

The architecture is intentionally modular. Its upstream checkpoints are part
of the selected model contract, not separately selected outputs:

1. C1/B4 provides the boundary-aware rigid path foundation;
2. E1b adds DINO-conditioned rigid/soft path behaviour;
3. E8a and E10a2 provide the contact-rooted deformation representation;
4. E15d jointly refines motion, contact, deformation and distributed wrench.

## Inputs

At inference the model consumes only observable or fixed scene information:

- the first two observed frames encoded by the existing observation stack;
- a canonical 128-point object surface cloud and point-valid mask;
- global DINO appearance features and point-aligned DINO features;
- object scale and initial pose/trajectory condition;
- floor-plane/boundary features and the boundary-valid mask.

Material labels, future contact, future trajectory, future deformation, and
motion-derived pressure targets are training/evaluation data only.

## Generated state

One temporal denoiser jointly generates four synchronized states for every
future frame:

| State | Channels | Meaning |
|---|---:|---|
| Rigid path | 6 | normalized COM translation and rotation representation |
| Contact state | 7 | activation, canonical contact anchor, local contact normal |
| Deformation latent | 24 | compact contact-rooted deformation trajectory code |
| Patch/wrench state | 12 | six covariance seed values, three pressure-centre seed values, three impulse values |

The pressure centre and patch covariance used by mechanics are subsequently
recomputed from the generated nonnegative point-pressure distribution. The
12-channel state is therefore a learned seed and communication channel, not a
deterministic correction to the pose.

## Architecture

```text
two observed frames     floor/boundary tokens       object point cloud
        |                        |                   + point DINO
        v                        v                          |
  frozen C1/B4 boundary-aware trunk                         |
        |                                                   |
        +------> frozen E1b DINO-conditioned path prior <---+
                             |
                             v
       noisy path + noisy contact + noisy deformation + noisy wrench
                             |
                             v
         shared temporal diffusion denoiser + global DINO
                             |
                 first clean-state estimate
             /          |          |          \
        path (6)   contact (7)  latent (24)  wrench seed (12)
             |          |                         |
             +----------+-------------------------+
                             |
          predicted pose transforms canonical surface points
                             |
          signed floor gaps + point velocity + point DINO
                             |
                             v
              nonnegative point-pressure decoder
                             |
        normalized pressure weights over 128 surface points
                             |
              +--------------+---------------+
              |                              |
       pressure centroid/covariance     generated net impulse
              |                              |
              +--------> torque = r x J <---+
                             |
                temporal mechanics feedback
                             |
                 revised path and wrench state
                             |
               pressure geometry recomputed once
                             |
             +---------------+----------------+
             |                                |
       COM + rotation                 frozen E10a2 graph refiner
                                              |
                                 per-point deformation trajectory
```

## What is learned and what is deterministic

Learned components predict the path, contact state, deformation latent,
patch/wrench seed, point-pressure logits, and same-step mechanics residual.

The following operations are deterministic conversions inside the computation
graph:

- converting the path token into COM and rotation;
- transforming canonical points with the generated pose;
- computing point-to-floor signed gaps and velocities;
- normalizing pressure logits into nonnegative weights;
- calculating pressure centroid and covariance from those weights;
- calculating torque from lever arm and impulse;
- decoding the deformation latent through the frozen graph decoder.

None of these operations projects, clamps, or moves the generated pose onto the
floor. They expose geometry and mechanics to the learned denoiser.

## Same-step mechanics feedback

The first denoising pass predicts path and wrench together. The pressure
decoder then obtains a distributed surface pressure field from the current
clean-pose estimate. A zero-initialized temporal feedback network consumes:

- path and contact state;
- patch/wrench state;
- pressure centroid and six covariance values;
- net impulse;
- derived torque.

It outputs learned residuals for the path and patch/wrench state in the same
reverse step. Pressure geometry is recomputed after that residual. This makes
the generated contact wrench a cause of path refinement rather than a detached
auxiliary prediction.

## Training

E15d initializes from E15c. Every training example starts at diffusion step 29.
The model performs 27 DDIM steps without storing gradients, producing the same
kind of late states encountered during free generation. Gradients are then
propagated through steps 2, 1, and 0.

Training combines:

- clean-state diffusion losses for path, contact, deformation, and wrench;
- deformation reconstruction and rigid-suppression losses;
- dissipative apex, terminal-relaxation, and support losses inherited from
  E13a;
- impulse/COM-acceleration and torque/angular-acceleration consistency;
- airborne zero-impulse and angular-persistence losses;
- reliability-weighted point-pressure, pressure-centre, and torque targets.

Motion-derived pressure supervision is weighted by impulse strength, available
near-floor surface support, and inverse-wrench fit. It does not enter inference.

## Inference

Inference is ordinary 30-step joint DDIM sampling from noise. The long roll-in
and three-step gradient window are training procedures only. Each sample
produces a complete path, contact sequence, pressure/wrench sequence, and
deformation trajectory. There is no oracle contact, future frame, material
label, pose projection, or post-hoc nonpenetration correction.

## Outputs

The model exposes:

- COM and rotation trajectory;
- contact activation, anchor, and local normal;
- per-point deformation trajectory;
- nonnegative pressure weight for each sampled surface point;
- pressure centroid and covariance/contact-area proxy;
- net impulse and derived torque.

## Selected evidence

Matched 30-step reverse generation on the full validation split:

| Metric | E14c matched baseline | E15d step 50 | E15d step 100 |
|---|---:|---:|---:|
| Patch-area ratio (target 1) | 3.347 | **2.946** | 2.992 |
| Pressure-centre error (radii) | **0.484** | 0.569 | 0.567 |
| COM RMSE (radii) | 0.560 | 0.535 | **0.533** |
| Rotation error (degrees) | 57.75 | 54.67 | **54.41** |
| Angular consistency | 0.000696 | 0.000564 | **0.000549** |
| Contact F1 | 0.9295 | 0.9299 | **0.9299** |
| Soft deformation direction | 0.0608 | **0.0619** | 0.0610 |

Step 50 is selected as the balanced E15d checkpoint. Step 100 is retained when
path/wrench accuracy matters more than patch area and soft direction.

## Limitations

1. Pressure supervision is inferred from motion rather than simulator point
   forces. Only 74.80% of active contact frames pass the reliability gate.
2. A pressure centre inferred from the recorded future may not correspond to a
   different plausible contact face sampled by diffusion.
3. The current mixed rigid/soft cache is floor-only. Generic boxes and walls
   were studied in the rigid branch but are not validated for E15d.
4. E15d depends on frozen C1/E1b, E8a and E10a2 modules. The failed E16
   consolidation shows that removing these priors requires a stronger path and
   contact objective than the direct model used there.
5. The sealed test split remains untouched.

## Implementation and experiment record

- pressure decoder and mechanics feedback:
  `experiments/dino_soft_diffusion_v1/patch_wrench_generation.py`;
- training, roll-in and audit:
  `experiments/dino_soft_diffusion_v1/train_patch_wrench_generation.py`;
- complete E15 experiment record:
  `docs/DINO_SOFT_DIFFUSION_E15_DYNAMIC_PRESSURE.md`;
- full mixed rigid/soft sequence:
  `experiments/dino_soft_diffusion_v1/README.md`.
