# E15 dynamic point-pressure experiments

## Goal

Retain E14c's same-step mechanics feedback while replacing uniform geometric
contact supervision with a pressure field learned from motion-derived force and
torque evidence. All model selection uses the mixed-floor validation split;
the sealed test split remains untouched.

## E15a — inverse-wrench feasibility audit

For each recorded contact frame, E15a computes normalized COM impulse and
angular-momentum change. It solves for the centre of pressure whose lever arm
best explains the recorded torque, then checks whether that centre lies inside
the convex hull of surface points within 0.08 object radii of the floor.

Validation results (208 episodes):

- 5,258 active contact frames;
- 3,933 reliable wrench frames (74.80% of active frames);
- median 9 candidate surface points per active frame;
- 68.47% of inferred pressure centres lie inside the candidate hull;
- inside-hull rate: 57.14% soft and 69.80% rigid;
- median centre-of-pressure step: 0.0289 object radii;
- median torque residual with uniform near-floor pressure: 3.547;
- median torque residual with the projected dynamic pressure centre: 0.310;
- median effective pressure support: 3.05 sampled points.

The dynamic centre reduces median torque residual by more than an order of
magnitude. The remaining torque component parallel to the net impulse is not
identifiable from a single centre of pressure; its median fraction is 0.165.
Soft-body pressure targets are less reliable, so subsequent losses must be
weighted by impulse strength and pressure-centre feasibility.

Decision: proceed to a geometry-conditioned point-pressure decoder. Near-floor
points define a permissive candidate region, while the loss supervises net
force, torque, centre of pressure, and temporal consistency rather than a
uniform binary contact mask.

Reproduction:

```bash
PYTHONPATH=src python -m experiments.dino_soft_diffusion_v1.audit_e15_inverse_wrench
```

Output: `runs/dino_soft_diffusion_v1/E15a_inverse_wrench_audit.json`.

## E15b — pose-conditioned point pressure and same-step wrench feedback

E15b retains E14c's learned same-step path feedback, but replaces its Gaussian
patch interpretation with a nonnegative pressure distribution over the sampled
surface. At every denoising step it first estimates the clean trajectory, then
recomputes each surface point's signed floor gap and velocity. A point decoder
uses that geometry, the generated contact/wrench state, and pointwise DINO
features to predict normalized pressure weights. Their centroid and covariance
are deterministic summaries of the generated pressure—not a pose correction.
The resulting net impulse and torque are fed through a zero-initialized temporal
network that jointly revises the path and wrench within the same denoising
step.

Training targets are inferred from recorded motion. COM acceleration supplies
net impulse, angular-velocity change supplies torque, and an inverse-wrench
solution supplies the pressure centre. Supervision is reliability-weighted by
impulse magnitude, candidate-point support, and inverse-wrench fit. Inference
uses none of these targets and performs no pose projection.

The original batch size exhausted local MPS memory before the first validation
checkpoint. Batch size 2 was stable at about 3--5 GB during training. A 50-step
resource smoke test passed, followed by 500 training steps. The validation
objective improved from 0.7670 at step 250 to 0.7625 at step 500, so step 500
was retained.

Fresh-seed 30-step reverse generation over all 208 validation episodes gives:

- patch-area ratio: 2.962 (target 1.0; matched E14c rerun 3.347);
- pressure-centre error: 0.574 object radii (matched E14c 0.484);
- COM RMSE: 0.545 object radii (matched E14c 0.560);
- rotation error: 55.05 degrees (matched E14c 57.75 degrees);
- contact F1: 0.928;
- angular consistency loss: 0.000658 (matched E14c 0.000696);
- soft deformation direction score: 0.0606;
- rigid deformation leakage: 0.00135.

For a fair comparison E14c was rerun with the corrected reducer, batch 8, and
the same seed. The path result is promising: rotation improves by 2.69 degrees,
COM by 0.015 radii, patch-area ratio by 0.385, and angular consistency slightly
improves. However, pressure-centre error worsens by 0.090 radii. E15b is
therefore a partial result, not a replacement for the current winner. The
discrepancy between improving one-step training losses and imperfect free
generation supports the planned E15c test: train the pressure/wrench feedback
through several differentiable reverse steps instead of supervising only one
independently noised step.

An initial batch-2 audit reported NaN patch metrics because the reducer took a
mean over mini-batches containing no active-contact frame. The reducer now sums
over active frames and divides by the global active-frame count; a full batch-8
rerun produced the finite values above. This was an evaluation bug, not a
non-finite model output.

Checkpoint and report:

- `runs/dino_soft_diffusion_v1/E15b_dynamic_pressure_smallbatch_best.pt`;
- `runs/dino_soft_diffusion_v1/E15b_dynamic_pressure_smallbatch.json`;
- `runs/dino_soft_diffusion_v1/E15b_dynamic_pressure_audit.json`.

Matched E14c audit:
`runs/dino_soft_diffusion_v1/E14c_patch_wrench_feedback_reaudit_batch8.json`.
