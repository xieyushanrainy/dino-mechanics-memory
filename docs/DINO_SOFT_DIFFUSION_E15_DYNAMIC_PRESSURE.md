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
