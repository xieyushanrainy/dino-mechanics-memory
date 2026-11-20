# Realistic box test-render audit v1

## Scope

Three explicitly authorized sealed-test episodes were selected because their
recorded dense trajectories contact a side wall. Predictions use only the two
observed frames, dense observation features, object geometry and box planes.
Ground truth is loaded only for rendering and the post-hoc dense-gap audit.

Each episode uses 16 B1e samples. The two deployable selectors are physics
consensus and the R5 learned ranker with alpha 0.5 and physics margin 0.05.

## Contact-focused rendering

The official realistic-1k GLB renderer is used with:

- a close wall-normal camera chosen from the recorded contact plane;
- smaller exact-point glyphs so the texture remains visible;
- stronger post-render contrast for contact shadows;
- three synchronized panels: ground truth, physics consensus and learned ranker;
- the minimum dense wall and floor gaps printed on each panel.

## Dense-geometry finding

The model's internal validity check uses the cached 512-point physics proxy.
All six predictions pass that check with numerical-scale proxy penetration.
Rechecking the rendered full point set exposes missed extremal points:

| test episode | selector | dense minimum wall gap | dense minimum floor gap |
|---|---|---:|---:|
| 01703d... impulse 0 | physics | +0.4 mm | -5.2 mm |
| 01703d... impulse 0 | learned | -9.9 mm | -7.3 mm |
| 4534e0... impulse 2 | physics / learned | -3.5 mm | -27.4 mm |
| 4f1943... impulse 7 | physics / learned | -7.5 mm | -56.1 mm |

Small negative gaps also occur in the recorded simulator output (up to 0.8 mm
in this sample), but the centimetre-scale predicted floor violations are not
simulation tolerance. The renderer therefore reveals a real sparse-geometry
blind spot: the native boundary chart is only as safe as the geometry supplied
to its clearance computation.

## Implication

The visualization does not invalidate the learned boundary chart, but it does
invalidate the stronger claim that its current 512-point proxy guarantees the
full object is non-penetrating. The next correction should retain the model and
selector while computing clearance from guaranteed support/extreme points or a
dense/hierarchical geometry set.
