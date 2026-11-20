# Realistic box support B2: unseen boundary generalization

## Question

Does the boundary-native model remain physically usable when the axis-aligned
collider differs from training geometry?

## Method

The promoted B1d checkpoint is evaluated with 16 unguided samples and the same
deployable physics consensus selector under four boundary conditions:

1. the recorded box;
2. every box plane scaled to 0.75x about the box centre;
3. every box plane scaled to 1.25x about the box centre;
4. an unseen floor-plus-nearest-wall subset made by removing the other planes.

The denoiser receives recomputed observation-relative plane tokens. The native
chart recomputes rotation-dependent feasible COM bounds at every decoded frame.
No output projection, future contact label, or test example is used.

Moving a collider changes the correct future, so comparison to the original
recorded trajectory would be invalid. This experiment reports only intrinsic
physics metrics. Floor episodes are retained as an unchanged control.

## Box-episode results

| boundary | valid selected | consensus | rest event | tail speed | tail angular / 180 | positive tail gap | max angular / 180 |
|---|---:|---:|---:|---:|---:|---:|---:|
| recorded box | 100% | 98.08% | 98.08% | 0.00933 | 0.00153 | 0.000000019 | 0.1015 |
| 0.75x box | 100% | 97.12% | 100% | 0.00478 | 0.00148 | 0.000000012 | 0.1109 |
| 1.25x box | 100% | 97.12% | 97.12% | 0.01309 | 0.00250 | 0.000000009 | 0.1138 |
| floor + nearest wall | 100% | 100% | 100% | 0.00323 | 0.00146 | 0.00977 | 0.0970 |

All 104 box episodes have at least one valid candidate in every condition. In
the 0.75x condition, eight episodes contain a mixture of feasible and
infeasible samples because some rotations do not fit the narrower box; the
validity-constrained selector nevertheless chooses a feasible trajectory in
all 104 episodes.

The wall-only positive tail gap is 0.0098 object radii, below the 0.02 contact
tolerance. It is larger than closed-box clearance because only the nearest wall
and floor remain active.

## Interpretation and limit

The representation transfers geometrically: resized and reduced plane sets do
not cause penetration, NaNs, or loss of rest consensus. This supports the
design goal of size/translation-aware axis-aligned boundaries without a
deterministic projection step.

It is not evidence that the generated counterfactual motion is the unique
correct motion; the corpus has no paired simulation under the altered
collider. Non-axis-aligned meshes and curved colliders remain unsupported by
the current bound chart and require a different local-contact chart or a
signed-distance representation.

## Artifacts

- `runs/realistic_box_support_diffusion_v1/B2_generalization.json`
- `runs/realistic_box_support_diffusion_v1/B2_{base,shrink,expand,wall}_bank.pt`
- `runs/realistic_box_support_diffusion_v1/B2_{base,shrink,expand,wall}_eval.json`

