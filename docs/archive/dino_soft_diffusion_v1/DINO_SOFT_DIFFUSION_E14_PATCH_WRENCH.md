# E14 contact-patch wrench experiments

> **Archived experiment record.** Retained for provenance; E15d is the selected mixed rigid/soft diffusion model.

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

## E14b — single-pass joint patch/wrench diffusion

E14b adds 12 jointly diffused channels to E13a:

- six Cholesky parameters for a positive-semidefinite 3-D patch covariance;
- a three-coordinate pressure centroid in the object's local frame;
- a three-coordinate contact impulse.

The covariance produces anisotropic surface weights. The pressure centroid and
impulse produce torque through their cross product. Linear acceleration is
matched to impulse after subtracting the episode's airborne acceleration, and
angular acceleration is matched to inverse-inertia times torque. E13a weights
are preserved initially by inserting zero input weights for the new channels.

Training reached its best validation objective at step 1,250. Denoising-time
impulse error improved from 0.414 at initialization to 0.345, while the path
error remained essentially unchanged. However, a fresh-seed 30-step reverse
audit rejected the architecture as the final model:

- contact F1: 0.928 (strong);
- generated patch area: 2.92 times the target area (too broad);
- pressure-centroid error: 0.486 object radii;
- COM RMSE: 0.578 object radii;
- rotation error: 61.12 degrees;
- no oracle inference input and no post-hoc pose projection.

The one-step objective improved while the full reverse chain worsened. The
single shared pass can predict a patch target from clean-context training, but
its generated patch/wrench does not feed back into the same step's path and
contact predictions. E14c therefore adds a second temporal feedback pass over
the first-pass path, patch, impulse, and their finite differences. Most of the
pretrained shared trunk will remain frozen so this iteration tests coupling
rather than unconstrained retraining.

## E14c — same-step patch-to-path feedback

E14c adds a two-block temporal feedback pass. The first pass predicts path,
contact, patch covariance, pressure centroid, and impulse. Those values plus
their temporal differences are re-encoded and added to the temporal feature
map before the final heads. The feedback block and output heads are trained
with 80% high-noise diffusion steps; the shared E14b/E13 trunk is frozen.

Fresh-seed full reverse results at step 750:

- patch-area ratio: 2.78 (E14b 2.92; lower is better, target 1.0);
- COM RMSE: 0.562 radii (E14b 0.578);
- rotation error: 59.32 degrees (E14b 61.12);
- contact F1: 0.926 (E14b 0.928);
- pressure-centroid error: 0.489 radii (E14b 0.486);
- rigid deformation leakage: 0.00135.

Same-step feedback transfers to free generation and improves path metrics, but
the generated patch remains much too broad and its pressure centre does not
improve. This is a partial result, not the winning model. E14d will keep this
architecture and add an explicit log patch-area loss at high diffusion noise.
If that fails, patch summaries should be replaced by a pointwise nonnegative
pressure decoder whose centroid and covariance are computed from its weights.

## E14d — explicit high-noise patch-area objective

E14d starts from E14c and adds a log-area loss on the generated covariance,
with 90% high-noise training steps. It tests whether the broad reverse patches
are simply a missing-objective problem.

At step 500, full reverse patch area is 2.83 times target, pressure-centroid
error is 0.491 radii, COM RMSE is 0.565 radii, and rotation error is 59.88
degrees. This is worse than E14c's 2.78 area ratio and 59.32-degree rotation.
The hypothesis is rejected: weighting a global covariance more strongly does
not make that representation stable through the reverse chain.

## E14e — pointwise nonnegative pressure decoder

E14e replaces the final Gaussian patch with a small geometry- and
point-DINO-conditioned decoder. It maps the compact diffused contact state to
128 nonnegative surface weights that sum to one. Patch centroid and covariance
are computed from those weights, and the generated total impulse is distributed
over the same weights before the torque loss. This makes patch area, support,
deformation spread, and torque share one contact representation.

The zero-initialized residual decoder initially reduced patch-area ratio to
2.63 and rotation error to 55.92 degrees, but its pressure-centroid error was
0.522 radii. Training it against the binary geometric contact patch reduced
the pointwise cross-entropy but did not transfer through reverse diffusion.
At step 500:

- patch-area ratio: 2.90;
- pressure-centroid error: 0.536 radii;
- COM RMSE: 0.562 radii;
- rotation error: 59.49 degrees;
- contact F1: 0.927;
- soft deformation direction: 0.0536;
- rigid deformation leakage: 0.00122.

The pointwise representation is mechanically appropriate, but the geometric
binary patch is not a sufficient pressure target. A broad geometric contact
area can carry a concentrated or asymmetric pressure distribution, and that
asymmetry determines torque. The next pointwise version should be supervised
by trajectory-derived pressure/wrench consistency across the full reverse
chain, or by simulator contact forces if they can be recovered, rather than by
uniform mass on all near-floor points.

## Conclusion

E14c is the best validated feasible architecture from this sequence. It is the
first version in which generated patch moments and impulse feed back into path
generation within the same denoising step, and it improves E14b's free-running
area, COM, and rotation metrics without an oracle input or pose projection.
It does not yet replace E13a + E13c as the project-wide winning deployed model:
its patch remains too broad and its inferred pressure centre remains noisy.

The experiments isolate two distinct requirements for the next model:

1. retain E14c's same-step patch/wrench-to-path feedback;
2. use E14e's pointwise nonnegative pressure representation, but learn it from
   dynamic wrench evidence (or simulator forces), not a uniform geometric
   contact mask.

Checkpoints and reports:

- `runs/dino_soft_diffusion_v1/E14b_patch_wrench_generation_best.pt`;
- `runs/dino_soft_diffusion_v1/E14c_patch_wrench_feedback_best.pt`;
- `runs/dino_soft_diffusion_v1/E14d_patch_area_feedback_best.pt`;
- `runs/dino_soft_diffusion_v1/E14e_pointwise_pressure_best.pt`.

All reported audits use the validation split. The sealed test split was not
used.

## Reproducibility

```bash
PYTHONPATH=src python -m experiments.dino_soft_diffusion_v1.audit_e14_patch_wrench_targets
```

Output: `runs/dino_soft_diffusion_v1/E14a_patch_wrench_target_audit.json`.
The sealed test split was not used.
