# Realistic box B4: diffusion-native rest-motion correction

## Question

Can the boundary diffusion model learn to stop sliding after contact without an
inference-time projection or a deterministic seated correction?

## Method

Starting from the protected B1e plateau checkpoint, decode the predicted clean
trajectory at every training diffusion step and apply two losses only on
persistent ground-truth rest frames:

1. zero tangential COM velocity relative to the gravity-supporting plane;
2. zero accumulated tangential drift from the first persistent rest frame.

This copies the useful supervision from `unified_contact_loss` into diffusion
training.  It does not modify trajectories after sampling.  Only the protected
box residual is trainable, so floor behavior is unchanged by construction.

Training used weights 5.0 (tangential velocity) and 1.0 (drift), learning rate
2e-6, and 2,000 updates.  The 500-step checkpoint is selected because later
updates continue to soften reconstruction without a material improvement in
the target motion losses.

## Clean-estimate validation

| metric | B1e | B4 step 500 |
|---|---:|---:|
| tangential rest loss | 0.01233 | **0.00706** |
| accumulated rest drift loss | 0.12174 | **0.06002** |
| box x0 loss | 0.26379 | 0.26685 |
| proxy max penetration | 4.5e-9 | 5.7e-8 |

## Deployable 16-sample validation

The comparison uses seed 1042, inferred contact/rest timing, nearest generated
support face, and the ordinary physics consensus.  It uses no oracle future.

| box metric | B1e | B4 step 500 |
|---|---:|---:|
| best-of-16 rotation | 37.09 deg | **36.95 deg** |
| selected rotation | **68.45 deg** | 69.35 deg |
| selected COM RMSE | **0.22942** | 0.24570 |
| invalid / floating | 0% / 0% | **0% / 0%** |
| selected rest speed | 0.01386 | **0.00846** |
| selected spike | **8.65%** | 9.62% |
| consensus approved | 98.08% | **100%** |

## Decision

B4 validates the mechanism: the missing diffusion objective, rather than a
required post-process, caused much of the visible sliding.  Promote step 500 as
the anti-slide candidate, but do not replace B1e globally until the support
stability and dense-geometry objectives are added.  The COM and selected-angle
regressions show that stronger or longer rest-motion training alone is not the
answer.

The next experiment must address the second visual failure separately.  A
zero-gap loss only asks whether *some* point touches a plane; it does not ask
whether the gravity line lies inside a sufficiently broad contact patch.  Use
a differentiable support-function margin on null-plan diffusion predictions,
and compute it from hull/extreme geometry rather than the current
order-preserving 512-point proxy.  Keep B4's rest-motion terms while monitoring
rotation, dense penetration, floating, and spike as hard regression gates.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt`
- `runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500_eval.json`
- `runs/realistic_box_support_diffusion_v1/B4_rest_motion.json`

