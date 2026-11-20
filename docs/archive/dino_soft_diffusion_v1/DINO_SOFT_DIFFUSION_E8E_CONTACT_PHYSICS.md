# E8e: contact-relative compression and amplitude losses

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

## Question

Can soft contact-relative physical losses prevent the predicted-contact latent
diffusion model from collapsing toward near-zero deformation, without using a
deterministic correction?

## Motivation from the data

The floor-only training set strongly supports an inward contact-normal prior:

- 94.8% of soft training contact events have positive inward deformation;
- 98.1% of soft validation contact events have positive inward deformation;
- mean contact-patch compression is 0.037 training and 0.041 validation radii;
- mean validation contact-frame deformation amplitude is 0.019 radii.

These measurements support a soft directional prior, but not a rule that the
single closest point must have maximum deformation.

## Method

E8e resumes the deployable E8c checkpoint and retains its predicted contact
patch.  At random diffusion steps it adds two learned-output losses:

```text
L_compression = relu(0.025 - predicted inward patch compression)^2
L_amplitude   = relu(0.015 - predicted contact-frame RMS amplitude)^2
```

Both thresholds are below the observed dataset means.  They act on the
diffusion output during training.  Inference remains ordinary unguided reverse
sampling: there is no projection, displacement edit, or deterministic contact
correction.

## Result

The plausibility-aware selector retained step 1,500.  The matched four-sample
audit covers all 208 UID-disjoint validation rollouts; test remains sealed.

| Full reverse metric | E8c | E8e | Change |
|---|---:|---:|---:|
| Contact-normal compression / radius | 0.01122 | **0.01651** | +47% |
| Contact-frame amplitude / radius | 0.01004 | **0.01248** | +24% |
| Whole-trajectory amplitude / radius | 0.00810 | **0.01099** | +36% |
| First direction cosine | 0.040 | **0.048** | +0.008 |
| Best-of-4 direction cosine | 0.100 | **0.111** | +0.011 |
| First RMSE / radius | **0.01765** | 0.01898 | worse |
| Rigid false deformation / radius | **0.00134** | 0.00135 | tied/worse |
| Penetrating point-frames | **0.014%** | 0.016% | worse |

E8e nearly recovers E7b's best-of-four direction (0.113) and E5's deformation
amplitude (0.01113), but does not surpass their balanced accuracy and rigid
preservation.

## Decision

Reject E8e as the retained balanced model.  Retain the experiment as evidence
that contact-relative compression and amplitude can be learned without an
inference-time correction.  Applying these losses after a 24-channel latent
bottleneck creates an amplitude/rigid-leakage tradeoff.

The next architecture should diffuse explicit contact-normal and tangential
coefficients alongside a residual propagation latent.  That exposes amplitude
to diffusion directly, rather than asking the compact residual latent and
frozen decoder to satisfy a late auxiliary hinge.

Checkpoint:
`runs/dino_soft_diffusion_v1/E8e_contact_physics_latent_diffusion_best.pt`

Audit:
`runs/dino_soft_diffusion_v1/E8e_contact_physics_latent_sample_audit.json`
