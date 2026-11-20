# DINO-conditioned rigid/soft diffusion v1: experiment summary

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Outcome

The experiment series establishes that DINO can condition one diffusion model
to produce different rigid and soft path dynamics without a material gate or
a deformation-retrieval bank. The strongest result is E1b: it learns soft
rebound while preserving the established C1 rigid trajectory prior.

The same conclusion does not yet fully extend to detailed point deformation.
E5 is the best balanced deformation checkpoint: it predicts deformation
magnitude, mostly leaves rigid objects undeformed, and rarely penetrates the
floor, but full reverse samples do not recover a coherent spatial deformation
direction. E7 proves that a compact learned latent can represent the missing
spatial mode and improves best-of-four candidate diversity, but the conditional
diffusion process still cannot reliably select that mode from observation.

All model selection and audits used the UID-disjoint validation split. The
test split remains sealed.

## Selected architecture

```text
two observed frames + object point cloud + pointwise DINO
                              |
                              +--> frozen C1 GNN/contact representation
                              |             |
                              |             v
                              +--> global DINO --> E1b path diffusion
                              |                       |
                              |                  COM + rotation
                              |                       |
                              |          decoded point/contact geometry
                              |                       |
                              +--> point DINO --------+--> E5 point diffusion
                                                          |
                                                per-point deformation
```

The C1 trunk supplies an observation- and boundary-conditioned prior. E1b adds
a shared DINO-conditioned residual denoiser for the six-channel COM/rotation
trajectory. A rigid-only distillation term protects C1 during training; there
is no material-dependent inference branch.

E5 jointly runs a shared pointwise denoiser. At each reverse step it converts
the current clean path estimate into signed floor gaps, vertical approach,
contact proximity, and time. These are deterministic input features, not a
post-hoc correction: the network still predicts the deformation stochastically.

## Evidence

The dataset audit first showed that DINO carries a strong broad material
signal: a linear DINO-only probe classified 25 of 26 validation objects as
soft or rigid. It did not reliably predict exact within-soft dynamics, which
motivated direct conditioning rather than a material classifier or scalar
stiffness gate.

### Path result: E1b

| Validation metric | Frozen C1 | E1b | Shuffled DINO |
|---|---:|---:|---:|
| Soft rebound / radius | 0.147 | **0.358** | 0.252 |
| Soft target rebound / radius | 0.340 | 0.340 | 0.340 |
| Soft best-of-4 rebound error / radius | 0.258 | **0.155** | 0.243 |
| Rigid rotation error | 51.89 deg | **51.87 deg** | 53.10 deg |
| Rigid COM RMSE / radius | 0.461 | **0.458** | 0.464 |

Checkpoint:
`runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt`

### Deformation result: E5

| Full reverse-sampling metric | E5 |
|---|---:|
| Soft deformation amplitude / radius | 0.01113 |
| Soft target amplitude / radius | 0.01555 |
| Soft first-sample deformation RMSE / radius | 0.01904 |
| Soft first-sample direction cosine | **0.042** |
| Rigid false deformation / radius | 0.00108 |
| Soft rebound / radius | 0.347 (target 0.340) |
| Penetrating point-frames | 0.015% |

With an exactly matched two-sample protocol, shuffling DINO reduces soft
rebound from 0.331 to 0.226 and increases rigid false deformation from 0.00107
to 0.00247 radii. This confirms causal use of the visual condition for broad
material behaviour. The deformation direction remains weak with either
condition, so it is not evidence of successful detailed shape generation.

Checkpoint:
`runs/dino_soft_diffusion_v1/E5_pose_geometry_condition_best.pt`

## What the iterations ruled out

- Random-noise point diffusion can look good under ordinary denoising metrics
  while failing from the terminal noise state. Full reverse sampling is the
  authoritative evaluation.
- Oversampling high noise improves the deformation direction only marginally.
- Supplying the clean path and explicit contact geometry helps calibration and
  penetration, but does not resolve the spatial mode.
- World-frame deformation targets are worse than canonical object-frame
  targets overall; E6 is rejected.
- A compact 24-channel-per-frame latent can reconstruct validation deformation
  with 0.782 direction cosine, so decoder capacity is not the main bottleneck.
- Diffusing that latent improves best-of-4 direction from 0.057 to 0.113 and
  reduces spatial error, rigid leakage, and penetration, but first-sample
  direction remains about 0.043 and amplitude is too low.
- Path-first sampling, velocity prediction, and per-frame latent normalization
  do not close the gap.

## Recommendation

Retain E1b as the path result and E5 as a documented deformation research
checkpoint. Do not present E5 as a solved deformation generator.

The compact-latent experiment has now isolated the remaining problem as
conditional mode inference rather than decoder capacity. The next experiment
should add observation evidence that is predictive of deformation direction
(for example local image features aligned to visible surface points and impact
geometry), or learn a validation-only plausibility/ranking objective that does
not use the recorded future. More loss reweighting, coordinate changes, or
normalization sweeps are unlikely to solve the missing information. Continue
to validate with full reverse samples, not only random-timestep reconstruction.

## Contact-centred follow-up (E8)

E8a--E8e tested the contact representation suggested by the historical
deformation bank.  A contact-centred autoencoder preserved the representation
ceiling (0.774 direction), and a learned clean-path contact head reached 0.868
F1.  Predicted contact did not improve full reverse diffusion because a sampled
rotation commonly chooses a different canonical contact face from the recorded
future.  Oracle contact nevertheless raised first/best-of-four direction from
0.043/0.113 to 0.125/0.186, proving that contact is a meaningful missing
condition.  Soft contact-normal compression losses increased generated contact
compression by 47%, but worsened balanced spatial and rigid metrics.

Retain E1b for mixed rigid/soft paths, E5 as the balanced point-deformation
research checkpoint, and E7b as the compact generative reference.  Retain E8d
as diagnostic evidence and E8e as a learned-physics loss result; neither is a
deployable replacement.  A future model should diffuse explicit normal and
tangential contact coefficients jointly with a residual propagation latent.

## Explicit coefficient follow-up (E9)

E9 tested that recommendation directly.  Normal compression, two tangential
coefficients, and spread plus a 16-channel residual reconstruct soft validation
deformation well (0.809 direction), but the analytic contact basis explains
only 1.67% of total deformation energy.  Under oracle-contact full reverse
sampling, the explicit-state model reaches 0.105/0.176 first/best-of-four
direction and 0.01183 amplitude, but underperforms E8d on error, direction, and
rigid leakage.  Removing the residual gives excellent rigid preservation but
collapses amplitude to 0.00130.

Therefore explicit coefficients are useful diagnostics and amplitude carriers,
not the principal deformation representation.  The remaining research target
is contact-rooted propagation through the object, ideally using a multiscale
graph or spectral basis with pointwise visual conditioning.  Predicted-contact
E9c was not run because the oracle-contact upper bound failed the acceptance
gate.
