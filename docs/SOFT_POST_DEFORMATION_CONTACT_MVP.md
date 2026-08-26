# Soft post-deformation contact corrector MVP

## Status

This is an isolated experiment downstream of selected V4. It does not modify
or fine-tune the material gate, routed physical path, interaction encoder,
DINO memory reader or V4 deformation loss.

```text
selected V4 final soft points (frozen)
                  |
       causal support corrector (trainable gate)
                  |
       deterministic boundary projection
                  |
         corrected final soft points
```

## Motivation

V4 deliberately learns deformation plausibility around a frozen causal pose.
It does not guarantee that the final deformed surface touches the floor at a
predicted impact, or stays outside every active boundary. This MVP assigns
those two responsibilities to a small post-deformation layer.

## Reused rigid-contact principles

- signed distance to every active plane;
- nearest-plane normal as the correction direction;
- Gaussian proximity so distant boundaries have little influence;
- contact-local activation rather than changing the whole airborne path;
- deterministic projection as the final non-penetration safeguard;
- frozen upstream proposal and explicit correction regularization.

The soft version makes a global translation of the already-deformed point
cloud. It therefore preserves all pairwise point differences and cannot erase,
amplify or reshape V4 deformation.

## Causal support correction

For each frame, the layer receives frozen physical features, normalized minimum
boundary distance, causal multi-bounce envelope and envelope velocity, current
shape scale, nearest normal and normalized time. A small MLP predicts contact
activation `g_t`.

With minimum signed distance `d_t`, radius `r`, deadzone `epsilon=0.005`,
causal envelope `e_t` and Gaussian proximity `q_t`, the learned support shift is

```text
gap_t   = max(d_t - epsilon*r, 0)
shift_t = -g_t * e_t * q_t * gap_t * nearest_normal_t.
```

This moves a floating object toward the support plane only during a causal
contact lobe. Two deterministic multi-plane projection passes then move any
penetrating result outward. The current floor and axis-aligned-box datasets
therefore receive a hard non-penetration safeguard.

## MVP loss

No ground-truth point position or ground-truth deformation is used.

```text
L_contact = 10.0 L_support_gap
          + 20.0 L_penetration
          + 1.0  L_airborne_change
          + 0.1  L_temporal
          + 0.05 L_correction_size.
```

`L_support_gap` asks causal contact frames to lie within `0.5%` radius of a
boundary. `L_penetration` penalizes any residual negative signed distance.
`L_airborne_change` protects low-envelope frames. The remaining terms suppress
jitter and unnecessarily large translations.

## Training contract

- pure-soft training and validation UIDs only;
- selected V4 checkpoint and all of its dependencies frozen and hash-checked;
- only the small contact activation MLP is optimized;
- sealed test excluded;
- initial untrained checkpoint evaluated at epoch zero for before/after
  comparison.

Run with:

```csh
csh -f scripts/train_soft_post_deformation_contact_mvp.csh \
  /path/to/new_datasets \
  runs/material_routed_deformation_v4_soft_contact_mvp/seed42
```

This experiment is successful only if support-gap/floating improves without
materially changing airborne frames or introducing correction jitter. Visual
inspection remains required after metric validation.
