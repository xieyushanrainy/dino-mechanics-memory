# E14 contact-patch wrench experiments

## Goal

Replace E13's fixed isotropic contact blob with a generated contact patch and
couple the patch's distributed impulse to translational and angular motion. The
correction remains inside the learned diffusion model: no inference-time pose
projection is introduced.

## E14a — target feasibility audit

The audit reconstructs the ground-truth deformed surface in world space. For
each floor-contact frame it records the contact-patch centroid and full 3 x 3
covariance in object-local coordinates. It also estimates a normal impulse from
vertical COM acceleration after subtracting the episode's median airborne
acceleration, and compares the resulting patch-centroid torque with the
recorded change in angular momentum.

Validation results (208 episodes):

- 6,674 contact frames, or 54.38% of valid frames;
- median 4 sampled points per patch (90th percentile 14);
- 66.62% of contact frames contain a rank-2 patch covariance;
- median normalized patch area proxy 0.0109 radius squared;
- 89.71% of contact frames have a positive normal-impulse proxy;
- patch impulse magnitude versus angular-momentum-change magnitude correlation:
  0.605.

The signed torque direction is not reliably explained by a scalar floor-normal
impulse (mean cosine -0.258 with a wide distribution). This is expected when
tangential friction, deformation, sparse surface sampling, and unknown pressure
asymmetry contribute to the recorded rotation. Therefore a scalar normal
impulse alone is too restrictive.

## Architecture decision

The feasible E14 generator should jointly diffuse:

1. path (COM and rotation), existing surface-contact state, and deformation;
2. a normalized symmetric patch covariance (six values);
3. a total 3-D contact impulse (three values), decomposed into normal and
   tangential components for losses and reporting.

The covariance defines anisotropic per-point pressure weights around the
generated contact centroid. The generated impulse is distributed over those
weights. At every clean-trajectory estimate, the model computes:

- net linear impulse from the weighted point impulses;
- net torque from the sum of lever-arm cross point-impulse terms;
- COM acceleration and angular acceleration from the generated path.

Training couples these quantities with momentum-consistency losses. A weak
normal-only target anchors the reliable component, while tangential impulse and
pressure asymmetry are learned through the trajectory consistency loss. Patch
moments are supervised only on active contact frames. Airborne frames receive a
zero-impulse loss and angular-velocity persistence loss.

The next experiment is E14b: initialize the shared denoiser from E13a, add the
patch/wrench diffusion state with zero-initialized input channels, and train the
new state and path/contact heads jointly at low learning rate.

## Reproducibility

```bash
PYTHONPATH=src python -m experiments.dino_soft_diffusion_v1.audit_e14_patch_wrench_targets
```

Output: `runs/dino_soft_diffusion_v1/E14a_patch_wrench_target_audit.json`.
The sealed test split was not used.
