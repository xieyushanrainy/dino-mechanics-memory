# Impulse-recurrence diffusion probe v1

**Date:** 2026-10-11  
**Budget:** five hours  
**Dataset:** realistic rigid v3, 4,137 train / 208 validation; sealed test excluded

## Question

Can learned contact wrenches solve the boundary problem when they generate motion
through a differentiable rigid-state recurrence, rather than being auxiliary
channels beside independently diffused COM and rotation increments?

## Representation

Diffuse a complete future contact program:

- initial normalized linear velocity (3), repeated across the sequence;
- initial angular step (3), repeated across the sequence;
- six per-plane contact activations;
- six per-plane linear impulses (18);
- six per-plane angular impulses (18).
- a small residual external linear/angular wrench (6) for frame-sampling error
  and effects not representable by a nonnegative plane-normal contact impulse.

The sampled state is decoded only through:

```text
v[t] = v[t-1] + gravity + residual_linear[t] + sum(active[t,m] * J[t,m])
c[t] = c[t-1] + radius * v[t]
w[t] = w[t-1] + residual_angular[t] + sum(active[t,m] * L[t,m])
R[t] = R[t-1] @ Exp(w[t])
```

At the first predicted frame, sampled initial velocity and angular step replace
the recurrence update. Thus impulses and angular impulses are the cause of later
COM and rotation; no independent pose trajectory exists to ignore them.

The contact lever arm is derived from the closest transformed canonical surface
point for each active plane. A wrench-consistency loss couples angular impulse to
`r × J`; a nonnegative-normal loss penalizes attractive normal impulses.

## Ordered gates

### R0 — oracle reconstruction

Construct equivalent per-plane wrenches from the ground-truth velocity and
angular-step changes, distribute them across oracle-active planes, and decode
them through the recurrence.

Continue only if validation COM error is below 0.02 radii, rotation error below
2 degrees, invalidity no worse than ground truth, and free-flight residuals are
small. Failure means the state parameterization is incomplete and training would
be uninterpretable.

### R1 — oracle-contact wrench diffusion

Train a 54-channel temporal diffusion model with step-updated pose-to-plane
geometry. Contact activations are still predicted, but oracle activation controls
the recurrence and geometry messages. The final two temporal blocks are
trainable; sampling is ordinary deterministic DDIM.

Pass if best-of-8 raw trajectories satisfy:

- invalid fraction below 70%;
- active-plane floating below 15%;
- joint plausible episode coverage at least 30%;
- best rotation no worse than 38 degrees;
- spike rate below 5%.

### R2 — predicted-contact recurrence

Run only if R1 passes. Replace oracle activation in both the recurrence and
dynamic geometry with sampled per-plane contact activation. No projection,
guidance, energy descent, filtering or oracle sample choice is allowed.

## Controls

- First two observed frames remain the only observation.
- Gravity is estimated once from training free-flight acceleration and frozen.
- Seed 42, eight fixed DDIM samples and the complete validation split are used.
- The old raw C3 trajectory and the mechanics-diffusion results remain controls.
- Physics metrics are computed on the raw recurrence output.
- Training stops after two non-improving scored checkpoints or a gate violation
that worsens with additional optimization.

## Registered adaptive ablations

If channel-wise wrench denoising improves its loss without improving integrated
paths, add a trajectory-space loss through the recurrence. If translation then
improves without rotation, replace independent angular impulse with explicit
rotation-dependent lever-arm torque `r(q) x J` plus a penalized learned
correction. Neither ablation changes inference or adds projection.
