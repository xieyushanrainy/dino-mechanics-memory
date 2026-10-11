# Learned contact-mechanics diffusion probe v1

**Date:** 2026-10-11  
**Budget:** five hours  
**Dataset:** realistic rigid v3, 4,137 train / 208 validation; sealed test excluded

## Question

Can a diffusion model learn non-penetrating, seated boundary interaction without
an inference-time projection when contact state, normal impulse, current pose
geometry and the SE(3) trajectory are predicted together?

## Controls

- The observed input remains the first two frames.
- The validated 20k SE(3) diffusion checkpoint supplies the warm start.
- Sampling remains ordinary deterministic DDIM (`eta=0`).
- No clearance decoder, completed-path projection, stable-face snap, energy
  descent, sample filtering or oracle best-sample selector is allowed.
- The 12 test UIDs remain sealed.
- All comparisons use seed 42 and the same eight validation samples.

## M1 — step-updated plane geometry

Diffuse 18 channels jointly: six incremental SE(3) residuals, six per-plane
contact activations and six nonnegative normal impulse magnitudes. At every
training and sampling denoiser call:

1. estimate the current clean trajectory from the noisy sample;
2. integrate its SE(3) increments and transform the 512 canonical points;
3. recompute per-plane minimum signed gap and normal/tangential velocity;
4. cross-attend from each trajectory frame to those dynamic plane tokens;
5. refine pose, contact and impulse noise predictions jointly.

Train first with oracle-active planes controlling the physics loss, while still
predicting contact channels. Continue from the best oracle checkpoint with the
model's own differentiable contact activations controlling the loss.

Loss terms are: diffusion MSE; zero-gap attraction for active planes; one-sided
repulsion for inactive planes; nonnegative impulse; discrete momentum balance;
and rest linear/angular velocity. Contact activity is supervised only during
training and is sampled at inference.

## M2 — point-to-plane boundary GNN

Keep M1's targets, sampler, losses, train/validation split and warm start. Replace
the per-plane minimum-gap token encoder with a dynamic point-to-plane graph based
on `GenericBoundaryGraph`:

- nodes are transformed canonical object points and valid boundary planes;
- edges contain plane normal, signed gap, normal velocity, tangential velocity,
  contact activation and normal impulse;
- the three nearest valid planes are retained per point, covering corners;
- pooled messages refine all 18 output channels;
- the final two temporal pose blocks and pose output are trainable.

Run oracle-contact physics first, then predicted-contact physics only if the
oracle run improves the pre-registered metrics.

## Metrics and gates

Primary metrics are computed from the raw sampled SE(3) trajectory:

- invalid path fraction: any penetration deeper than 0.01 radii;
- active-plane floating rate: oracle-active plane gap above 0.02 radii, counted
  separately for every plane;
- rest speed and rest angular speed;
- best-of-8 joint plausible episode coverage;
- committed and best-of-8 rotation error and spike rate;
- contact F1 and corner recall;
- momentum residual and predicted support impulse during rest.

M1 passes the oracle gate if it improves both invalidity and active-plane
floating over raw SE(3), without exceeding 35 degrees best-of-8 rotation or 5%
spikes. Predicted-contact training is useful only if committed corner recall and
joint plausible coverage improve together. M2 is supported only if it improves
the same raw-trajectory physics metrics over M1; diffusion loss alone cannot
select a checkpoint.

## Stopping rule

Use short smoke tests for tensor/device correctness, then 5k checkpoints. Extend
only when a physical metric is still improving. Stop an arm when two consecutive
checkpoints fail to improve joint coverage or when rotation/spike gates regress.
