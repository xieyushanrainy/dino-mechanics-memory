# Net-wrench boundary-aware diffusion plan v1

**Date:** 2026-10-11  
**Budget:** eight hours, iterative  
**Dataset:** realistic rigid v3 full non-test split first; Kubric fallback/control  
**Sealed test:** excluded

## Question

Can diffusion learn boundary-aware rigid motion without inference-time projection
when it generates a compact net body wrench that is integrated into SE(3), rather
than a non-identifiable allocation of six independent plane wrenches?

## N0 representation audit

Use 18 channels per frame: repeated initial linear velocity (3), repeated initial
angular step (3), six contact activations, net linear impulse (3), and net angular
impulse (3). Decode only through a differentiable recurrence. Oracle targets must
reconstruct validation COM below 0.02 radii and rotation below 2 degrees.

## N1 oracle-contact epsilon diffusion

Use the pretrained temporal backbone, but new input/output layers. At every
denoising step, decode the provisional clean wrench, transform the canonical
surface, and cross-attend to all boundary planes using signed gap, normal and
tangential velocity, relative plane point, contact identity and normal support.

Training combines diffusion loss, late-weighted trajectory loss, active zero-gap
attraction, inactive penetration repulsion, inward-velocity penalty, rest support
(`net_force + gravity = 0`) and angular-rest loss. Inference is ordinary DDIM.

Pass gates on raw best-of-4 validation samples:

- best rotation <=45 degrees;
- invalid-path fraction <70%;
- active-plane floating <20%;
- spike rate <10%;
- joint plausible episode coverage >=20%.

## N2 adaptive branch

If N1 diffusion loss converges without rollout improvement, change only the
prediction parameterization from epsilon to clean wrench (`x0`). If N1/N2 passes,
replace oracle contact with soft sampled contact activation. If compact net wrench
passes but contact attribution remains weak, add a learned plane allocator whose
summed force/lever-arm torque drives the same recurrence.

Kubric is used only if the realistic representation audit fails or if a matched
synthetic control is needed to distinguish implementation failure from realistic
multimodality.

## Controls

No projection, penetration correction, seated descent, guidance, rejection,
filtering, oracle sample selection, or future ground truth at inference. Seed 42,
fixed validation split, four samples during iteration and eight for a passing
candidate. Stop a branch after two scored checkpoints without joint improvement.
