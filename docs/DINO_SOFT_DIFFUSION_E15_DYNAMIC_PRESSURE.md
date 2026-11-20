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

## E15c — truncated reverse-process training

E15c starts from E15b and differentiates through three consecutive DDIM steps
instead of training only an isolated denoising step. Each window begins from a
ground-truth trajectory corrupted at a randomly selected diffusion time. The
model's predicted clean path, contact, deformation, and pressure/wrench state
are used to construct the next noisier-state estimate, so later predictions in
the window consume the model's own geometry and wrench. All new trainable
modules are included in gradient clipping. Batch size 1 is required on local
MPS; a 10-step resource smoke test passed before the full run.

At step 125 the denoising validation objective improved to 0.7229 from E15b's
0.7625. Step 250 was marginally better at 0.7225 and was retained. Relative to
E15b, pressure cross-entropy decreased from 63.3 to 40.8 and patch-moment error
from 1.78 to 1.67.

Matched full reverse results over 208 validation episodes:

| Metric | E15b | E15c | Change |
|---|---:|---:|---:|
| Patch-area ratio | 2.9617 | 2.9663 | +0.0046 |
| Pressure-centre error (radii) | 0.5742 | 0.5710 | -0.0032 |
| COM RMSE (radii) | 0.5452 | 0.5408 | -0.0044 |
| Rotation error (degrees) | 55.05 | 55.17 | +0.12 |
| Angular consistency | 0.000658 | 0.000587 | -10.8% |
| Soft deformation direction | 0.0606 | 0.0616 | +0.0010 |
| Contact F1 | 0.9283 | 0.9279 | -0.0004 |

The three-step window transfers to COM, angular consistency, deformation
direction, and a small pressure-centre gain without materially changing area,
rotation, contact, or rigid leakage. It is a valid incremental result, but the
pressure-centre gain is too small to declare the localisation problem solved.
The next iteration should expose the differentiable window to states produced
by a much longer no-gradient reverse roll-in. This tests whether the remaining
gap is primarily train/test state-distribution mismatch.

Checkpoint and reports:

- `runs/dino_soft_diffusion_v1/E15c_truncated_reverse_best.pt`;
- `runs/dino_soft_diffusion_v1/E15c_truncated_reverse.json`;
- `runs/dino_soft_diffusion_v1/E15c_truncated_reverse_audit.json`.

## E15d — generated-state roll-in

E15c still starts each short window from analytically noised ground truth. E15d
instead starts at diffusion step 29, runs 27 DDIM steps without storing
gradients, and differentiates through steps 2, 1, and 0. The loss therefore
sees the late states produced by the model's own reverse process while memory
remains close to a three-step unroll. E15d initializes from E15c and uses a
lower learning rate of 1e-5.

The ordinary denoising objective selected step 50 (0.7226); step 100 was only
0.00025 worse. Both were given full matched reverse audits because that
one-step objective does not directly measure the purpose of roll-in training.

| Metric | E15c | E15d step 50 | E15d step 100 |
|---|---:|---:|---:|
| Patch-area ratio | 2.9663 | **2.9457** | 2.9920 |
| Pressure-centre error (radii) | 0.5710 | 0.5686 | **0.5669** |
| COM RMSE (radii) | 0.5408 | 0.5355 | **0.5332** |
| Rotation error (degrees) | 55.17 | 54.67 | **54.41** |
| Angular consistency | 0.000587 | 0.000564 | **0.000549** |
| Contact F1 | 0.9279 | 0.9299 | **0.9299** |
| Soft deformation direction | 0.0616 | **0.0619** | 0.0610 |
| Rigid deformation leakage | 0.001351 | 0.001351 | **0.001334** |

The roll-in hypothesis is supported: step 50 improves every principal reported
metric over E15c while rigid leakage is unchanged at the shown precision.
Continuing to step 100 further improves the
pressure centre, COM, rotation, angular consistency, contact F1, and rigid
leakage, but gives back patch area and soft direction. Step 50 is the balanced
E15d checkpoint; step 100 is preferable when path/wrench accuracy is the
priority. E15d step 50 is now the selected mixed rigid/soft diffusion model.
The inferred pressure centre remains less accurate than E14c's compact
Gaussian summary, despite producing a substantially better generated path;
this is retained as a known limitation rather than a reason to prefer the
earlier stack.

This last discrepancy is partly a target-definition issue. The recorded
pressure centre belongs to the recorded future, while a generated trajectory
may select another plausible rotation/contact face. The final planned ablation
therefore reduces direct recorded-centre supervision and emphasizes wrench
self-consistency with the generated future; it must retain the area and path
gains to be accepted.

Checkpoints and reports:

- `runs/dino_soft_diffusion_v1/E15d_generated_rollin_best.pt` (step 50);
- `runs/dino_soft_diffusion_v1/E15d_generated_rollin_step100.pt`;
- `runs/dino_soft_diffusion_v1/E15d_generated_rollin.json`;
- `runs/dino_soft_diffusion_v1/E15d_generated_rollin_audit.json`;
- `runs/dino_soft_diffusion_v1/E15d_generated_rollin_step100_audit.json`.

## E15e — generated-future self-consistency ablation

E15e tests whether direct supervision from the recorded future is preventing
the pressure field from matching a different, but plausible, generated future.
It starts from balanced E15d step 50, keeps the 27-step roll-in and three-step
gradient window, removes pointwise pressure/recorded-centre/recorded-torque
losses, reduces the direct patch-moment weight from 0.5 to 0.1, and increases
generated angular-consistency weight from 0.1 to 0.5. It trains for 50 steps at
5e-6.

Matched full reverse results relative to E15d step 50:

| Metric | E15d step 50 | E15e | Result |
|---|---:|---:|---|
| Patch-area ratio | **2.9457** | 2.9570 | worse |
| Pressure-centre error (radii) | **0.5686** | 0.5696 | worse |
| COM RMSE (radii) | 0.5355 | **0.5340** | better |
| Rotation error (degrees) | 54.67 | **54.56** | better |
| Linear consistency | 0.000322 | **0.000319** | better |
| Angular consistency | 0.000564 | **0.000560** | better |
| Contact F1 | 0.9299 | **0.9301** | better |
| Soft deformation direction | **0.0619** | 0.0616 | worse |

The ablation confirms that generated-future self-consistency can improve path
and mechanics, but removing the pressure targets does not improve the pressure
field itself. Because the acceptance criterion required retaining patch area
and deformation quality, E15e is not the balanced winner. E15d step 50 remains
the recommended balanced checkpoint; E15d step 100 remains the strongest
path/wrench checkpoint from this sequence.

Checkpoint and reports:

- `runs/dino_soft_diffusion_v1/E15e_generated_self_consistency_best.pt`;
- `runs/dino_soft_diffusion_v1/E15e_generated_self_consistency.json`;
- `runs/dino_soft_diffusion_v1/E15e_generated_self_consistency_audit.json`.

## Sequence conclusion

The central recommendation is validated. Nonnegative point pressure is useful
only when its geometry-derived wrench feeds the path in the same denoising
step, and training must expose that feedback to states from the model's own
reverse process. E15d is the first experiment in this sequence to improve all
principal matched free-running metrics over its predecessor without increasing
rigid deformation at a meaningful scale. The remaining limitation is
pressure identifiability: motion-derived centres are reliable for roughly
three quarters of contact frames and correspond to one recorded future, while
the conditional diffusion model can generate a different plausible contact
face. Simulator point forces would provide the cleanest next supervision.

All model selection and reporting above use the validation split. No oracle
input, deterministic pose projection, or sealed-test example was used.
